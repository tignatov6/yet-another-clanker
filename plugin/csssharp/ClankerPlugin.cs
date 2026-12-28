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
//   css_yca_mode shadow|angles|buttons|full|off
//   css_yca_watch <slot|off>     -- shadow-mode chat readout target
//   css_yca_status               -- mode, sidecar reachability, queue sizes
//   css_yca_leftsign 1|-1        -- flip derived left_move sign if needed
//   css_yca_threshold 0..1       -- button probability threshold (buttons mode)
//   css_yca_absangles 0|1        -- full-mode experiment: network-owned absolute angles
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
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using CounterStrikeSharp.API;
using CounterStrikeSharp.API.Core;
using CounterStrikeSharp.API.Core.Attributes;
using System.Runtime.InteropServices;
using CounterStrikeSharp.API.Modules.Commands;
using CounterStrikeSharp.API.Modules.Memory;
using CounterStrikeSharp.API.Modules.Memory.DynamicFunctions;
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
    private long _stepsApplied;    // full-mode steps written into bot cmds
    private long _stepsFallback;   // full-mode ticks left to the bot AI (empty queue)
    private bool _absAngles;       // full-mode experiment: absolute accumulated angles (css_yca_absangles)
    private readonly Dictionary<int, float[]> _absAngleBySlot = new(); // slot -> [pitch, yaw] (guarded by _mapLock)
    private DateTime _lastReplyUtc = DateTime.MinValue;
    private int _errorLogTick = -100;

    public override void Load(bool hotReload)
    {
        RegisterListener<Listeners.OnTick>(OnTick);
        AddCommand("css_yca_mode", "Clanker mode: shadow|angles|buttons|full|off", CmdMode);
        AddCommand("css_yca_watch", "Clanker shadow watch target slot (or 'off')", CmdWatch);
        AddCommand("css_yca_status", "Clanker status", CmdStatus);
        AddCommand("css_yca_leftsign", "Clanker derived left_move sign: 1 or -1", CmdLeftSign);
        AddCommand("css_yca_threshold", "Clanker button threshold 0..1", CmdThreshold);
        AddCommand("css_yca_absangles", "Absolute-angle experiment for full mode: 0|1", CmdAbsAngles);
        AddCommand("css_yca_help", "Clanker help", (p, c) => Reply(c, HelpText()));

        _cts = new CancellationTokenSource();
        _udp = new UdpClient();
        _udp.Connect(IPAddress.Loopback, _sidecarPort);
        var ct = _cts.Token;
        _ = Task.Run(() => ReceiveLoop(ct), ct);
        TryInstallRunCommandHook(); // Linux-only; no-op + warning elsewhere
        Logger.LogInformation(
            "[clanker] loaded, mode={Mode}, sidecar={Addr}:{Port}",
            _mode, IPAddress.Loopback, _sidecarPort);
    }

    public override void Unload(bool hotReload)
    {
        if (_runCommandHook != null && _runCommandHandler != null)
        {
            try { _runCommandHook.Unhook(_runCommandHandler, HookMode.Pre); }
            catch { /* server is going away anyway */ }
            _runCommandHook = null;
            _runCommandHandler = null;
        }
        _cts?.Cancel();
        _udp?.Close();
        _udp = null;
        Logger.LogInformation("[clanker] unloaded");
    }

    // ---- commands ----------------------------------------------------------
    private static string HelpText() =>
        "yca: css_yca_mode shadow|angles|buttons|full|off | " +
        "css_yca_watch <slot|off> | css_yca_status | " +
        "css_yca_leftsign 1|-1 | css_yca_threshold <0..1> | css_yca_absangles 0|1 | " +
        "full = rewrite bot usercmd via PlayerRunCommand detour (Linux; bots only)";

    private static void Reply(CommandInfo info, string msg) =>
        info.ReplyToCommand($"[clanker] {msg}");

    private void CmdMode(CCSPlayerController? player, CommandInfo info)
    {
        var arg = info.GetArg(1).Trim().ToLowerInvariant();
        if (arg is "shadow" or "angles" or "buttons" or "full" or "off")
        {
            _mode = arg;
            lock (_stateLock) { _queues.Clear(); }
            Reply(info, $"mode = {arg}");
        }
        else Reply(info, $"unknown mode '{arg}'. Use shadow|angles|buttons|full|off");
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

    private void CmdAbsAngles(CCSPlayerController? player, CommandInfo info)
    {
        var arg = info.GetArg(1).Trim().ToLowerInvariant();
        if (arg is "1" or "on" or "true")
        {
            _absAngles = true;
            lock (_mapLock) { _absAngleBySlot.Clear(); }
            Reply(info, "absangles = on (full-mode experiment: network owns the heading; expect drift)");
        }
        else if (arg is "0" or "off" or "false")
        {
            _absAngles = false;
            lock (_mapLock) { _absAngleBySlot.Clear(); }
            Reply(info, "absangles = off (AI-base angles + predicted deltas)");
        }
        else Reply(info, $"unknown arg '{arg}'. Use 1|0");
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
            $"queued_steps={queued} applied={Interlocked.Read(ref _stepsApplied)} " +
            $"fallback={Interlocked.Read(ref _stepsFallback)} " +
            $"absangles={(_absAngles ? "on" : "off")} " +
            $"full_hook={(_runCommandHook != null ? "on" : "off")} " +
            $"sidecar=127.0.0.1:{_sidecarPort}");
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
        var effective = _mode;
        if (_mode == "full")
        {
            // Hook installed (Linux): predictions are applied from the
            // PlayerRunCommand detour instead.  Without it (non-Linux or
            // failed install) "full" degrades to experimental "buttons".
            if (_runCommandHook != null) return;
            effective = "buttons";
        }
        if (effective is not ("angles" or "buttons")) return;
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
            pawn.EyeAngles = ang;
            if (effective == "buttons") ApplyButtons(controller, pawn, step);
        }
    }

    // Buttons the model drives (step indices 4..14); everything else keeps
    // whatever it already had.  Bit positions are the engine's IN_* bits
    // (CounterStrikeSharp PlayerButtons enum).
    private const ulong FullControlledMask =
        (1UL << 0) | (1UL << 1) | (1UL << 2) | (1UL << 3) | (1UL << 4) |   // ATTACK JUMP DUCK FORWARD BACK
        (1UL << 9) | (1UL << 10) | (1UL << 11) | (1UL << 13) |              // MOVELEFT MOVERIGHT ATTACK2 RELOAD
        (1UL << 17) | (1UL << 33);                                           // WALK SCOREBOARD

    // Desired held-button mask from one predicted step.
    // step layout: [d_pitch, d_yaw, fwd, left, FIRE, JUMP, DUCK, FORWARD,
    //               BACK, LEFT, RIGHT, RIGHTCLICK, RELOAD, SCOREBOARD, WALK]
    private ulong DesiredHeldMask(float[] step)
    {
        ulong held = 0;
        void Set(ulong bit, bool on) { if (on) held |= bit; }
        Set(1UL << 0, step[4] > _threshold);                                   // ATTACK
        Set(1UL << 1, step[5] > _threshold);                                   // JUMP
        Set(1UL << 2, step[6] > _threshold);                                   // DUCK
        Set(1UL << 3, step[7] > _threshold || step[2] > 0.5f);                 // FORWARD
        Set(1UL << 4, step[8] > _threshold || step[2] < -0.5f);                // BACK
        Set(1UL << 9, step[9] > _threshold || step[3] * _leftSign > 0.5f);     // MOVELEFT
        Set(1UL << 10, step[10] > _threshold || step[3] * _leftSign < -0.5f);  // MOVERIGHT
        Set(1UL << 11, step[11] > _threshold);                                 // ATTACK2
        Set(1UL << 13, step[12] > _threshold);                                 // RELOAD
        Set(1UL << 33, step[13] > _threshold);                                 // SCOREBOARD
        Set(1UL << 17, step[14] > _threshold);                                 // WALK
        return held;
    }

    private void ApplyButtons(CCSPlayerController controller, CCSPlayerPawn pawn, float[] step)
    {
        // Best-effort pawn button-state write (mode "buttons"; the bot AI
        // may overwrite it later in the same tick -- use "full" for real
        // control).  Only the model-controlled bits are replaced.
        var ms = pawn.MovementServices?.As<CCSPlayer_MovementServices>();
        if (ms == null) return;
        var states = ms.Buttons.ButtonStates;
        states[0] = (states[0] & ~FullControlledMask) | DesiredHeldMask(step);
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

    // ---- full mode: PlayerRunCommand detour (Linux x64 offsets) -----------
    //
    // CCSPlayer_MovementServices::PlayerRunCommand(services, cmd) is a
    // virtual function; a PRE detour lets us rewrite the bot's usercmd
    // before the engine consumes it -- the only reliable way to drive a
    // bot (view angles + forward/left move + all button planes) from
    // CounterStrikeSharp.  Technique and vtable index mirror the
    // reference project XBribo/CS2-Bot-Controller (Metamod); the field
    // offsets below were measured from the pinned protobuf-3.21.8
    // generated classes (s2sdk usercmd/cs_usercmd protos) combined with
    // BotController's verified PlayerCommand host layout
    // (sizeof(PlayerCommand)==144 on Linux).  They are NOT verified on
    // Windows (152 bytes; MSVC protobuf layout may differ), so the hook
    // is Linux-only; elsewhere "full" falls back to "buttons".
    private const int FullVtableIndexLinux = 26; // Windows would be 25

    // Field offsets (Linux x64).  PlayerCommand: 16-byte host block
    // (vptr + cmdNum @+8), then the CSGOUserCmdPB subobject at +16;
    // every protobuf message carries its _impl_ at +16 with _has_bits_
    // (uint32) first and _cached_size_ second.
    private const int CmdBaseOff = 64;        // CSGOUserCmdPB._impl_.base_
    private const int CmdButtonsOff = 96;     // CInButtonState.m_pButtonStates[0] (member @88 + vptr)
    private const int CmdHistoryOff = 40;     // CSGOUserCmdPB._impl_.input_history_ (RepeatedPtrField)
    private const int CmdAttack1Off = 76;     // attack1_start_history_index_
    private const int CmdAttack2Off = 80;     // attack2_start_history_index_
    private const int CsgoHasBitsOff = 32;    // CSGOUserCmdPB _impl_._has_bits_ (16 host + 16 impl)
    private const int BaseButtonsPbOff = 56;  // CBaseUserCmdPB._impl_.buttons_pb_
    private const int BaseViewAnglesOff = 64; // CBaseUserCmdPB._impl_.viewangles_
    private const int BaseForwardOff = 88;    // forwardmove_
    private const int BaseLeftOff = 92;       // leftmove_
    private const int BaseMouseDxOff = 112;   // mousedx_
    private const int BaseMouseDyOff = 116;   // mousedy_
    private const int BaseSubtickOff = 24;    // subtick_moves_ (RepeatedPtrField)
    private const int PbImplHasBitsOff = 16;  // any PB message: _impl_ @+16, has-bits @+16
    private const int QaXOff = 24, QaYOff = 28, QaZOff = 32;         // CMsgQAngle x/y/z
    private const int BtnPb1Off = 24, BtnPb2Off = 32, BtnPb3Off = 40; // CInButtonStatePB states
    private const int HistViewAnglesOff = 24; // CSGOInputHistoryEntryPB.view_angles_
    private const int StepButtonOff = 24;     // CSubtickMoveStep.button_
    private const int StepPressedOff = 32;    // pressed_
    private const int StepAnalogFwdOff = 40;  // analog_forward_delta_
    private const int StepAnalogLeftOff = 44; // analog_left_delta_
    private const int StepPitchDeltaOff = 48; // pitch_delta_
    private const int StepYawDeltaOff = 52;   // yaw_delta_
    private const int RpfSizeOff = 8;         // RepeatedPtrField.current_size_
    private const int RpfRepOff = 16;         // RepeatedPtrField.rep_
    private const int RepElementsOff = 8;     // Rep.elements[]

    private void TryInstallRunCommandHook()
    {
        if (!RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
        {
            Logger.LogWarning(
                "[clanker] full mode: command offsets verified only on Linux; " +
                "PlayerRunCommand hook disabled, 'full' behaves like 'buttons'");
            return;
        }
        try
        {
            _runCommandHook = new VirtualFunctionVoid<IntPtr, IntPtr>(
                "CCSPlayer_MovementServices", FullVtableIndexLinux);
            if (_runCommandHook.Handle == IntPtr.Zero)
            {
                Logger.LogWarning(
                    "[clanker] full mode: vtable symbol CCSPlayer_MovementServices " +
                    "not resolved; 'full' behaves like 'buttons'");
                _runCommandHook = null;
                return;
            }
            _runCommandHandler = OnPlayerRunCommand;
            _runCommandHook.Hook(_runCommandHandler, HookMode.Pre);
            Logger.LogInformation(
                "[clanker] full mode: PlayerRunCommand hook installed (vtable idx {Idx})",
                FullVtableIndexLinux);
        }
        catch (Exception e)
        {
            _runCommandHook = null;
            _runCommandHandler = null;
            Logger.LogError(e,
                "[clanker] full mode: PlayerRunCommand hook failed; 'full' behaves like 'buttons'");
        }
    }

    // (Re)build services-ptr -> slot for live bots.  Called every tick in
    // full mode; pawn/movement-services objects are stable while alive,
    // so the map also covers commands generated between our OnTick runs.
    private void RefreshServicesMap()
    {
        var fresh = new Dictionary<IntPtr, int>();
        foreach (var controller in Utilities.GetPlayers())
        {
            try
            {
                if (!controller.IsBot || !controller.IsValid || !controller.PawnIsAlive) continue;
                var pawn = controller.PlayerPawn.Value;
                if (pawn == null || !pawn.IsValid) continue;
                var ms = pawn.MovementServices?.As<CCSPlayer_MovementServices>();
                if (ms == null) continue;
                fresh[ms.Handle] = controller.Slot;
            }
            catch { /* skip this player this tick */ }
        }
        lock (_mapLock)
        {
            _servicesToSlot.Clear();
            foreach (var kv in fresh) _servicesToSlot[kv.Key] = kv.Value;
            // Dead/respawned bots restart their absolute-angle accumulation
            // from the AI cmd angles instead of a stale pre-death heading.
            if (_absAngles && _absAngleBySlot.Count > 0)
            {
                var alive = new HashSet<int>(fresh.Values);
                foreach (var s in new List<int>(_absAngleBySlot.Keys))
                    if (!alive.Contains(s)) _absAngleBySlot.Remove(s);
            }
        }
    }

    private HookResult OnPlayerRunCommand(DynamicHook hook)
    {
        try
        {
            if (_mode != "full") return HookResult.Continue;
            var services = hook.GetParam<IntPtr>(0);
            var cmd = hook.GetParam<IntPtr>(1);
            if (!Plausible(services) || !Plausible(cmd)) return HookResult.Continue;

            int slot;
            lock (_mapLock)
            {
                // Humans and unknown pawns are never in the map: untouched.
                if (!_servicesToSlot.TryGetValue(services, out slot))
                    return HookResult.Continue;
            }

            // PlayerRunCommand can fire more than once for the same
            // command number; apply (and consume a prediction) only once.
            var cmdNum = Marshal.ReadInt32(cmd, 8);
            if (cmdNum <= 0 || cmdNum > 2_000_000_000) return HookResult.Continue;
            lock (_mapLock)
            {
                if (_lastCmdNumBySlot.TryGetValue(slot, out var last) && last == cmdNum)
                    return HookResult.Continue;
                _lastCmdNumBySlot[slot] = cmdNum;
            }

            float[]? step;
            lock (_stateLock)
            {
                if (!_queues.TryGetValue(slot, out var q) || q.Count == 0)
                {
                    Interlocked.Increment(ref _stepsFallback);
                    return HookResult.Continue; // no fresh prediction: bot keeps its own command
                }
                step = q.Dequeue();
                Interlocked.Increment(ref _stepsApplied);
                if (q.Count > 40) q.Clear();
            }

            ApplyStepToCommand(cmd, slot, step);
        }
        catch (Exception e)
        {
            if (_tick - _errorLogTick > 640)
            {
                _errorLogTick = _tick;
                Logger.LogError(e, "[clanker] PlayerRunCommand hook error");
            }
        }
        return HookResult.Continue;
    }

    private void ApplyStepToCommand(IntPtr cmd, int slot, float[] step)
    {
        var held = DesiredHeldMask(step);
        var mask = FullControlledMask;

        ulong prevHeld;
        lock (_mapLock)
        {
            _prevHeldBySlot.TryGetValue(slot, out prevHeld);
            _prevHeldBySlot[slot] = held;
        }

        // CInButtonState planes: [0]=final hold, [1]=changed vs previous
        // tick (press/release edge), [2]=unused for forced bits.  This is
        // BotController's ApplyUsercmdControls math for a constant mask.
        var s0 = (ulong)Marshal.ReadInt64(cmd, CmdButtonsOff);
        var s1 = (ulong)Marshal.ReadInt64(cmd, CmdButtonsOff + 8);
        var s2 = (ulong)Marshal.ReadInt64(cmd, CmdButtonsOff + 16);
        s0 = (s0 & ~mask) | held;
        s1 = (s1 & ~mask) | ((prevHeld ^ held) & mask);
        s2 &= ~mask;
        Marshal.WriteInt64(cmd, CmdButtonsOff, (long)s0);
        Marshal.WriteInt64(cmd, CmdButtonsOff + 8, (long)s1);
        Marshal.WriteInt64(cmd, CmdButtonsOff + 16, (long)s2);

        var basePtr = Marshal.ReadIntPtr(cmd, CmdBaseOff);
        if (!Plausible(basePtr)) return; // buttons (the critical part) are already written

        // Protobuf mirror of the same button planes.
        var buttonsPb = Marshal.ReadIntPtr(basePtr, BaseButtonsPbOff);
        if (Plausible(buttonsPb))
        {
            Marshal.WriteInt64(buttonsPb, BtnPb1Off, (long)s0);
            Marshal.WriteInt64(buttonsPb, BtnPb2Off, (long)s1);
            Marshal.WriteInt64(buttonsPb, BtnPb3Off, (long)s2);
            OrHasBits(buttonsPb, PbImplHasBitsOff, 0x07u); // buttonstate1|2|3 present
        }

        // Analog move axes replace whatever the bot AI chose.
        WriteF(basePtr, BaseForwardOff, Math.Clamp(step[2], -1f, 1f));
        WriteF(basePtr, BaseLeftOff, Math.Clamp(step[3] * _leftSign, -1f, 1f));
        OrHasBits(basePtr, PbImplHasBitsOff, 0x40u | 0x80u); // forwardmove|leftmove present

        // View angles, mirrored into every input-history entry so
        // interp/shooting agree.  Default: AI cmd angles + predicted
        // delta (hybrid -- the bot AI still owns the base heading).
        // With _absAngles (experiment): ignore the AI base entirely and
        // integrate the predicted deltas into a per-slot accumulator
        // seeded from the cmd angles on first use -- the network owns
        // the heading (and will drift: it was trained on true deltas,
        // so closed-loop errors integrate instead of being corrected).
        var viewAngles = Marshal.ReadIntPtr(basePtr, BaseViewAnglesOff);
        if (Plausible(viewAngles))
        {
            var pitch = Math.Clamp(ReadF(viewAngles, QaXOff) + step[0], -89f, 89f);
            var yaw = Wrap180(ReadF(viewAngles, QaYOff) + step[1]);
            if (_absAngles)
            {
                lock (_mapLock)
                {
                    if (!_absAngleBySlot.TryGetValue(slot, out var acc))
                    {
                        acc = new[] { pitch, yaw };
                        _absAngleBySlot[slot] = acc;
                    }
                    else
                    {
                        acc[0] = Math.Clamp(acc[0] + step[0], -89f, 89f);
                        acc[1] = Wrap180(acc[1] + step[1]);
                    }
                    pitch = acc[0];
                    yaw = acc[1];
                }
            }
            WriteQAngle(viewAngles, pitch, yaw);
            WriteHistoryAngles(cmd, pitch, yaw);
            ClearMouseDelta(basePtr);
            SyncPawnAngles(slot, pitch, yaw);
        }

        ClearSubtickDeltas(basePtr, mask);

        // No fire pressed -> no stale AI history index may register a shot.
        if ((held & 1UL) == 0)
        {
            Marshal.WriteInt32(cmd, CmdAttack1Off, -1);
            OrHasBits(cmd, CsgoHasBitsOff, 0x20u);
        }
        if ((held & (1UL << 11)) == 0)
        {
            Marshal.WriteInt32(cmd, CmdAttack2Off, -1);
            OrHasBits(cmd, CsgoHasBitsOff, 0x40u);
        }
    }

    private static void WriteQAngle(IntPtr qa, float pitch, float yaw)
    {
        WriteF(qa, QaXOff, pitch);
        WriteF(qa, QaYOff, yaw);
        WriteF(qa, QaZOff, 0f);
        OrHasBits(qa, PbImplHasBitsOff, 0x07u); // x|y|z present
    }

    private static void WriteHistoryAngles(IntPtr cmd, float pitch, float yaw)
    {
        var count = Marshal.ReadInt32(cmd, CmdHistoryOff + RpfSizeOff);
        if (count <= 0 || count > 64) return;
        var rep = Marshal.ReadIntPtr(cmd, CmdHistoryOff + RpfRepOff);
        if (!Plausible(rep)) return;
        var elements = IntPtr.Add(rep, RepElementsOff);
        for (var i = 0; i < count; i++)
        {
            var entry = Marshal.ReadIntPtr(elements, i * IntPtr.Size);
            if (!Plausible(entry)) continue;
            var qa = Marshal.ReadIntPtr(entry, HistViewAnglesOff);
            if (!Plausible(qa)) continue;
            WriteQAngle(qa, pitch, yaw);
        }
    }

    private static void ClearMouseDelta(IntPtr basePtr)
    {
        // clear_mousedx()/clear_mousedy() equivalents.
        Marshal.WriteInt32(basePtr, BaseMouseDxOff, 0);
        Marshal.WriteInt32(basePtr, BaseMouseDyOff, 0);
        AndHasBits(basePtr, PbImplHasBitsOff, ~(0x1000u | 0x2000u));
    }

    private static void ClearSubtickDeltas(IntPtr basePtr, ulong controlledMask)
    {
        var count = Marshal.ReadInt32(basePtr, BaseSubtickOff + RpfSizeOff);
        if (count <= 0 || count > 64) return;
        var rep = Marshal.ReadIntPtr(basePtr, BaseSubtickOff + RpfRepOff);
        if (!Plausible(rep)) return;
        var elements = IntPtr.Add(rep, RepElementsOff);
        for (var i = 0; i < count; i++)
        {
            var step = Marshal.ReadIntPtr(elements, i * IntPtr.Size);
            if (!Plausible(step)) continue;
            // Our axes/angles replace any subtick analog deltas the AI added.
            WriteF(step, StepAnalogFwdOff, 0f);
            WriteF(step, StepAnalogLeftOff, 0f);
            WriteF(step, StepPitchDeltaOff, 0f);
            WriteF(step, StepYawDeltaOff, 0f);
            AndHasBits(step, PbImplHasBitsOff, ~(0x08u | 0x10u | 0x20u | 0x40u)); // analog_f|analog_l|pitch|yaw
            // Strip controlled buttons out of subtick steps (mirrors BotController).
            var btn = (ulong)Marshal.ReadInt64(step, StepButtonOff);
            var remaining = btn & ~controlledMask;
            if (remaining != btn)
            {
                Marshal.WriteInt64(step, StepButtonOff, (long)remaining);
                if (remaining == 0) Marshal.WriteByte(step, StepPressedOff, 0);
            }
        }
    }

    private void SyncPawnAngles(int slot, float pitch, float yaw)
    {
        // Keep the pawn's eye angles in step with the rewritten command so
        // next tick's observed state (and the sidecar history) reflects
        // what the model drove.  Best effort: never break the detour.
        try
        {
            var controller = Utilities.GetPlayerFromSlot(slot);
            var pawn = controller?.PlayerPawn.Value;
            if (controller == null || pawn == null || !pawn.IsValid || !controller.IsBot) return;
            var ang = pawn.EyeAngles;
            ang.X = pitch;
            ang.Y = yaw;
            ang.Z = 0f;
        }
        catch { /* best effort only */ }
    }

    private static bool Plausible(IntPtr p) => p != IntPtr.Zero && (p.ToInt64() & 7) == 0;

    private static float ReadF(IntPtr p, int off) =>
        BitConverter.Int32BitsToSingle(Marshal.ReadInt32(p, off));

    private static void WriteF(IntPtr p, int off, float v) =>
        Marshal.WriteInt32(p, off, BitConverter.SingleToInt32Bits(v));

    // Raw protobuf field writes must also flip the field's has-bit, like
    // the generated setters do (uint32 word at _impl_+0).
    private static void OrHasBits(IntPtr obj, int off, uint mask) =>
        Marshal.WriteInt32(obj, off, Marshal.ReadInt32(obj, off) | (int)mask);

    private static void AndHasBits(IntPtr obj, int off, uint mask) =>
        Marshal.WriteInt32(obj, off, Marshal.ReadInt32(obj, off) & (int)mask);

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
