// yet-another-clanker — CounterStrikeSharp server plugin (CS2).
//
// Collects per-tick player state on the dedicated server, sends it to the
// Python inference sidecar (plugin/inference_server.py) over UDP using the
// binary protocol in plugin/protocol.py, and (depending on mode) either
// just logs predictions ("shadow", default) or drives bots with them
// ("angles" / "buttons").  All CounterStrikeSharp API symbols used here
// were verified against the upstream source (roflmuffin/CounterStrikeSharp).
//
// Commands (usable from chat as !yca_* or !yca_* without css_ prefix in
// some builds, and from server.cfg / RCON):
//   css_yca_mode shadow|angles|buttons|off
//   css_yca_watch <slot|off>     -- shadow-mode chat readout target
//   css_yca_status               -- mode, sidecar reachability, queue sizes
//   css_yca_leftsign 1|-1        -- flip derived left_move sign if needed
//   css_yca_threshold 0..1       -- button probability threshold (buttons mode)
//
// Modes:
//   shadow  : no interference; predictions shown to the watched player.
//   angles  : bots' view angles follow predicted d_pitch/d_yaw steps.
//             (CounterStrikeSharp has no usercmd hook, so movement/buttons
//             cannot be forced reliably -- see README in this folder.)
//   buttons : angles + best-effort write of the pawn button state from
//             predicted button probabilities. NOTE: the server bot AI may
//             overwrite this within the same tick; treat as experimental.
//   off     : plugin sends nothing (sidecar keeps running, unused).
//
// Localhost only by design: run inference_server.py on the same machine.

using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using System.Threading.Tasks;
using CounterStrikeSharp.API;
using CounterStrikeSharp.API.Core;
using CounterStrikeSharp.API.Core.Attributes;
using CounterStrikeSharp.API.Modules.Commands;
using CounterStrikeSharp.API.Modules.Utils;
using Microsoft.Extensions.Logging;

namespace Clanker;

[MinimumApiVersion(80)]
public class ClankerPlugin : BasePlugin
{
    public override string ModuleName => "yet-another-clanker (neural action predictor)";
    public override string ModuleVersion => "1.0.0";
    public override string ModuleAuthor => "yet-another-clanker contributors";
    public override string ModuleDescription =>
        "Sends per-tick player state to a local Python inference sidecar and optionally drives bots with its predictions.";

    // ---- configuration (changed via css_yca_* commands) ------------------
    private string _mode = "shadow";       // shadow | angles | buttons | off
    private int _watchSlot = -1;           // shadow readout target (-1 = none)
    private float _leftSign = 1.0f;        // derived left_move sign multiplier
    private float _threshold = 0.5f;       // button probability threshold
    private int _sidecarPort = 27077;

    // ---- runtime state ----------------------------------------------------
    private UdpClient? _udp;
    private CancellationTokenSource? _cts;
    private readonly object _stateLock = new();
    private readonly Dictionary<int, Queue<float[]>> _queues = new();
    private readonly Dictionary<int, float[][]> _latest = new();
    private int _tick;
    private int _lastReplyTick = -1;
    private DateTime _lastReplyUtc = DateTime.MinValue;
    private int _errorLogTick = -100;

    public override void Load(bool hotReload)
    {
        RegisterListener<Listeners.OnTick>(OnTick);
        AddCommand("css_yca_mode", "Clanker mode: shadow|angles|buttons|off", CmdMode);
        AddCommand("css_yca_watch", "Clanker shadow watch target slot (or 'off')", CmdWatch);
        AddCommand("css_yca_status", "Clanker status", CmdStatus);
        AddCommand("css_yca_leftsign", "Clanker derived left_move sign: 1 or -1", CmdLeftSign);
        AddCommand("css_yca_threshold", "Clanker button threshold 0..1", CmdThreshold);
        AddCommand("css_yca_help", "Clanker help", (p, c) => Reply(c, HelpText()));

        _cts = new CancellationTokenSource();
        _udp = new UdpClient();
        _udp.Connect(IPAddress.Loopback, _sidecarPort);
        var ct = _cts.Token;
        _ = Task.Run(() => ReceiveLoop(ct), ct);
        Logger.LogInformation(
            "[clanker] loaded, mode={Mode}, sidecar={Addr}:{Port}",
            _mode, IPAddress.Loopback, _sidecarPort);
    }

    public override void Unload(bool hotReload)
    {
        _cts?.Cancel();
        _udp?.Close();
        _udp = null;
        Logger.LogInformation("[clanker] unloaded");
    }

    // ---- commands ----------------------------------------------------------
    private static string HelpText() =>
        "yca: css_yca_mode shadow|angles|buttons|off | " +
        "css_yca_watch <slot|off> | css_yca_status | " +
        "css_yca_leftsign 1|-1 | css_yca_threshold <0..1>";

    private static void Reply(CommandInfo info, string msg) =>
        info.ReplyToCommand($"[clanker] {msg}");

    private void CmdMode(CCSPlayerController? player, CommandInfo info)
    {
        var arg = info.GetArg(1).Trim().ToLowerInvariant();
        if (arg is "shadow" or "angles" or "buttons" or "off")
        {
            _mode = arg;
            lock (_stateLock) { _queues.Clear(); }
            Reply(info, $"mode = {arg}");
        }
        else Reply(info, $"unknown mode '{arg}'. Use shadow|angles|buttons|off");
    }

    private void CmdWatch(CCSPlayerController? player, CommandInfo info)
    {
        var arg = info.GetArg(1).Trim();
        if (arg.Equals("off", StringComparison.OrdinalIgnoreCase)
            || !int.TryParse(arg, out _watchSlot))
        {
            _watchSlot = -1;
            Reply(info, "watch off");
        }
        else Reply(info, $"watching slot {_watchSlot} (shadow readout)");
    }

    private void CmdLeftSign(CCSPlayerController? player, CommandInfo info)
    {
        if (float.TryParse(info.GetArg(1), out var v) && (Math.Abs(v - 1f) < 0.01f || Math.Abs(v + 1f) < 0.01f))
        {
            _leftSign = v;
            Reply(info, $"leftsign = {v}");
        }
        else Reply(info, "usage: css_yca_leftsign 1|-1");
    }

    private void CmdThreshold(CCSPlayerController? player, CommandInfo info)
    {
        if (float.TryParse(info.GetArg(1), out var v) && v >= 0f && v <= 1f)
        {
            _threshold = v;
            Reply(info, $"threshold = {v}");
        }
        else Reply(info, "usage: css_yca_threshold <0..1>");
    }

    private void CmdStatus(CCSPlayerController? player, CommandInfo info)
    {
        var age = _lastReplyUtc == DateTime.MinValue
            ? -1 : (int)(DateTime.UtcNow - _lastReplyUtc).TotalSeconds;
        int queued;
        lock (_stateLock)
        {
            queued = 0;
            foreach (var q in _queues.Values) queued += q.Count;
        }
        Reply(info,
            $"mode={_mode} watch={_watchSlot} tick={_tick} " +
            $"last_reply_tick={_lastReplyTick} reply_age_s={age} " +
            $"queued_steps={queued} sidecar=127.0.0.1:{_sidecarPort}");
    }

    // ---- per-tick collection + apply ---------------------------------------
    private void OnTick()
    {
        try
        {
            _tick++;
            ApplyPredictions();
            if (_mode != "off" && _udp != null)
            {
                var packet = BuildPacket(_tick);
                if (packet != null)
                    _ = _udp.SendAsync(packet, packet.Length);
            }
            if (_mode == "shadow") ShadowReadout();
        }
        catch (Exception e)
        {
            if (_tick - _errorLogTick > 640)
            {
                _errorLogTick = _tick;
                Logger.LogError(e, "[clanker] tick error");
            }
        }
    }

    private void ApplyPredictions()
    {
        if (_mode is not ("angles" or "buttons")) return;
        foreach (var controller in Utilities.GetPlayers())
        {
            if (!controller.IsBot || !controller.IsValid) continue;
            var pawn = controller.PlayerPawn.Value;
            if (pawn == null || !pawn.IsValid || !controller.PawnIsAlive) continue;
            float[]? step;
            lock (_stateLock)
            {
                if (!_queues.TryGetValue(controller.Slot, out var q) || q.Count == 0)
                    continue;
                step = q.Dequeue();
                if (q.Count > 40) q.Clear(); // sidecar stalled: drop stale steps
            }
            // predicted numeric deltas for the next tick (deg)
            var ang = pawn.EyeAngles;
            ang.X = Math.Clamp(ang.X + step[0], -89f, 89f);
            ang.Y = Wrap180(ang.Y + step[1]);
            if (_mode == "buttons") ApplyButtons(controller, pawn, step);
        }
    }

    private void ApplyButtons(CCSPlayerController controller, CCSPlayerPawn pawn, float[] step)
    {
        // step layout: [d_pitch, d_yaw, fwd, left, FIRE, JUMP, DUCK, FORWARD,
        //               BACK, LEFT, RIGHT, RIGHTCLICK, RELOAD, SCOREBOARD, WALK]
        var ms = pawn.MovementServices?.As<CCSPlayer_MovementServices>();
        if (ms == null) return;
        var states = ms.Buttons.ButtonStates;
        var cur = (PlayerButtons)states[0];
        void Set(PlayerButtons bit, bool on) =>
            cur = on ? cur | bit : cur & ~bit;
        Set(PlayerButtons.Attack, step[4] > _threshold);
        Set(PlayerButtons.Jump, step[5] > _threshold);
        Set(PlayerButtons.Duck, step[6] > _threshold);
        Set(PlayerButtons.Forward, step[7] > _threshold || step[2] > 0.5f);
        Set(PlayerButtons.Back, step[8] > _threshold || step[2] < -0.5f);
        Set(PlayerButtons.Moveleft, step[9] > _threshold || step[3] * _leftSign > 0.5f);
        Set(PlayerButtons.Moveright, step[10] > _threshold || step[3] * _leftSign < -0.5f);
        Set(PlayerButtons.Attack2, step[11] > _threshold);
        Set(PlayerButtons.Reload, step[12] > _threshold);
        Set(PlayerButtons.Walk, step[14] > _threshold);
        states[0] = (ulong)cur;
    }

    private void ShadowReadout()
    {
        if (_watchSlot < 0 || _tick % 32 != 0) return;
        float[][]? pred;
        lock (_stateLock)
        {
            if (!_latest.TryGetValue(_watchSlot, out pred)) return;
        }
        var watcher = Utilities.GetPlayerFromSlot(_watchSlot);
        if (watcher == null || pred.Length == 0) return;
        var s0 = pred[0];
        watcher.PrintToChat(
            $"[clanker t+1] d_pitch={s0[0]:F2} d_yaw={s0[1]:F2} " +
            $"fwd={s0[2]:F2} left={s0[3]:F2} " +
            $"FIRE={s0[4]:F2} FWD={s0[7]:F2} (cum d_yaw20={Sum(pred, 1):F1})");
    }

    private static float Sum(float[][] pred, int col)
    {
        var t = 0f;
        foreach (var row in pred) t += row[col];
        return t;
    }

    private static float Wrap180(float yaw)
    {
        while (yaw > 180f) yaw -= 360f;
        while (yaw < -180f) yaw += 360f;
        return yaw;
    }

    // ---- packet building (plugin/protocol.py v1) ----------------------------
    private byte[]? BuildPacket(int tick)
    {
        var players = Utilities.GetPlayers();
        if (players.Count == 0) return null;
        using var ms = new MemoryStream(10 + 64 * players.Count);
        using var w = new BinaryWriter(ms);
        w.Write(System.Text.Encoding.ASCII.GetBytes("YAC1"));
        w.Write((uint)tick);
        w.Write((ushort)players.Count);
        foreach (var controller in players)
            WritePlayer(w, controller);
        w.Flush();
        return ms.ToArray();
    }

    private void WritePlayer(BinaryWriter w, CCSPlayerController controller)
    {
        var pawn = controller.PlayerPawn.IsValid ? controller.PlayerPawn.Value : null;
        var alive = pawn != null && controller.PawnIsAlive;

        float x = 0, y = 0, z = 0, vx = 0, vy = 0, vz = 0;
        float pitch = 0, yaw = 0, health = 0, armor = 0, duck = 0;
        bool helmet = false, defuser = false, walking = false,
             airborne = false, scoped = false;
        byte weaponCat = 7;
        byte grenMask = 0;
        uint buttons = 0;
        float fwd = 0, left = 0;

        if (pawn != null)
        {
            var pos = pawn.AbsOrigin;
            if (pos != null) { x = pos.X; y = pos.Y; z = pos.Z; }
            var vel = pawn.AbsVelocity;
            vx = vel.X; vy = vel.Y; vz = vel.Z;
            pitch = pawn.EyeAngles.X; yaw = pawn.EyeAngles.Y;
            health = pawn.Health;
            armor = pawn.ArmorValue;
            helmet = controller.PawnHasHelmet;
            defuser = controller.PawnHasDefuser;
            walking = pawn.IsWalking;
            scoped = pawn.IsScoped;
            airborne = (pawn.Flags & 1u) == 0; // FL_ONGROUND = 1<<0
            var ms = pawn.MovementServices?.As<CCSPlayer_MovementServices>();
            duck = ms?.DuckAmount ?? 0f;
            weaponCat = (byte)WeaponCat(ActiveWeaponName(pawn));
            grenMask = GrenadeMask(pawn);
            var held = HeldButtons(controller);
            buttons = MapButtons(held);
            fwd = PanelValue(held, PlayerButtons.Forward, PlayerButtons.Back);
            left = _leftSign * PanelValue(held, PlayerButtons.Moveleft, PlayerButtons.Moveright);
        }

        byte flags = (byte)((helmet ? 1 : 0) | (defuser ? 2 : 0) |
                            (walking ? 4 : 0) | (airborne ? 8 : 0) |
                            (scoped ? 16 : 0));
        // "<BBBBBB2x13fI": slot, alive, team, weapon_cat, flags, grenade_mask
        w.Write((byte)controller.Slot);
        w.Write((byte)(alive ? 1 : 0));
        w.Write((byte)controller.Team);
        w.Write(weaponCat);
        w.Write(flags);
        w.Write(grenMask);
        w.Write((ushort)0); // 2x pad
        w.Write(x); w.Write(y); w.Write(z);
        w.Write(vx); w.Write(vy); w.Write(vz);
        w.Write(pitch); w.Write(yaw);
        w.Write(health); w.Write(armor); w.Write(duck);
        w.Write(fwd); w.Write(left);
        w.Write(buttons);
    }

    private static float PanelValue(PlayerButtons held, PlayerButtons plus, PlayerButtons minus) =>
        (held.HasFlag(plus) ? 1f : 0f) - (held.HasFlag(minus) ? 1f : 0f);

    private static PlayerButtons HeldButtons(CCSPlayerController controller)
    {
        try { return controller.Buttons; }
        catch { return 0; } // spectators have no pawn movement services
    }

    // CCS# PlayerButtons (64-bit) -> protocol wire bits (plugin/features.py)
    private static uint MapButtons(PlayerButtons held)
    {
        uint bits = 0;
        if (held.HasFlag(PlayerButtons.Attack)) bits |= 1u << 0;
        if (held.HasFlag(PlayerButtons.Jump)) bits |= 1u << 1;
        if (held.HasFlag(PlayerButtons.Duck)) bits |= 1u << 2;
        if (held.HasFlag(PlayerButtons.Forward)) bits |= 1u << 3;
        if (held.HasFlag(PlayerButtons.Back)) bits |= 1u << 4;
        if (held.HasFlag(PlayerButtons.Moveleft)) bits |= 1u << 9;
        if (held.HasFlag(PlayerButtons.Moveright)) bits |= 1u << 10;
        if (held.HasFlag(PlayerButtons.Attack2)) bits |= 1u << 11;
        if (held.HasFlag(PlayerButtons.Reload)) bits |= 1u << 13;
        if (held.HasFlag(PlayerButtons.Scoreboard)) bits |= 1u << 16;
        return bits;
    }

    private static string ActiveWeaponName(CCSPlayerPawn pawn)
    {
        try
        {
            var weapon = pawn.WeaponServices?.ActiveWeapon.Value;
            return weapon?.DesignerName ?? "";
        }
        catch { return ""; }
    }

    private static byte GrenadeMask(CCSPlayerPawn pawn)
    {
        byte mask = 0;
        try
        {
            var weapons = pawn.WeaponServices?.MyWeapons;
            if (weapons == null) return 0;
            foreach (var handle in weapons)
            {
                var name = handle.Value?.DesignerName ?? "";
                if (name.Contains("hegrenade")) mask |= 1;
                else if (name.Contains("flashbang")) mask |= 2;
                else if (name.Contains("smokegrenade")) mask |= 4;
                else if (name.Contains("molotov") || name.Contains("incgrenade")) mask |= 8;
                else if (name.Contains("decoy")) mask |= 16;
            }
        }
        catch { /* fall through with whatever was collected */ }
        return mask;
    }

    // Mirrors src/common.py weapon_cat() categories (0..7 order).
    private static int WeaponCat(string designerName)
    {
        var n = (designerName ?? "").Trim().ToLowerInvariant();
        if (n.StartsWith("weapon_")) n = n.Substring("weapon_".Length);
        return n switch
        {
            "glock" or "usp_silencer" or "hkp2000" or "elite" or "p250"
                or "fiveseven" or "tec9" or "cz75a" or "revolver" or "deagle" => 0,
            "ak47" or "m4a1" or "m4a1_silencer" or "galilar" or "famas"
                or "sg556" or "aug" => 1,
            "awp" or "ssg08" or "scar20" or "g3sg1" => 2,
            "mac10" or "mp9" or "mp7" or "mp5sd" or "ump45" or "p90"
                or "bizon" => 3,
            "nova" or "xm1014" or "mag7" or "sawedoff" or "m249" or "negev" => 4,
            "hegrenade" or "flashbang" or "smokegrenade" or "molotov"
                or "incgrenade" or "decoy" => 6,
            _ => n.StartsWith("knife") || n.Contains("bayonet") ? 5 : 7,
        };
    }

    // ---- sidecar replies ------------------------------------------------------
    private async Task ReceiveLoop(CancellationToken ct)
    {
        var udp = _udp;
        if (udp == null) return;
        try
        {
            while (!ct.IsCancellationRequested)
            {
                var res = await udp.ReceiveAsync(ct);
                ParseReply(res.Buffer);
            }
        }
        catch (OperationCanceledException) { }
        catch (ObjectDisposedException) { }
        catch (Exception e)
        {
            Logger.LogError(e, "[clanker] receive loop stopped");
        }
    }

    private void ParseReply(byte[] buf)
    {
        if (buf.Length < 12) return;
        using var ms = new MemoryStream(buf);
        using var r = new BinaryReader(ms);
        var magic = System.Text.Encoding.ASCII.GetString(r.ReadBytes(4));
        if (magic != "YAR1") return;
        var tick = r.ReadUInt32();
        var count = r.ReadUInt16();
        _ = r.ReadUInt16(); // horizon (informational; steps are self-sized)
        lock (_stateLock)
        {
            _lastReplyTick = (int)tick;
            _lastReplyUtc = DateTime.UtcNow;
            for (var i = 0; i < count; i++)
            {
                int slot = r.ReadByte();
                int ok = r.ReadByte();
                _ = r.ReadUInt16(); // reserved
                // remaining bytes for this player are consumed below by
                // reading horizon*15 floats; horizon comes from the header
                // -- reread from buf offset 10.
                var horizon = BitConverter.ToUInt16(buf, 10);
                var steps = new float[horizon][];
                for (var s = 0; s < horizon; s++)
                {
                    var row = new float[15];
                    for (var d = 0; d < 15; d++) row[d] = r.ReadSingle();
                    steps[s] = row;
                }
                if (ok == 0) continue;
                _latest[slot] = steps;
                if (!_queues.TryGetValue(slot, out var q))
                {
                    q = new Queue<float[]>();
                    _queues[slot] = q;
                }
                foreach (var row in steps) q.Enqueue(row);
                if (q.Count > 200)
                    while (q.Count > 40) q.Dequeue();
            }
        }
    }
}
