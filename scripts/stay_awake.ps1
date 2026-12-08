# Keeps Windows from idle-sleeping while a long GPU chain runs (the overnight chain died when the laptop slept at 00:24).
# Uses the same API media players use (SetThreadExecutionState); it changes no system setting and stops with this process.
# A closed lid or a manual Sleep still sleeps.
$code = @"
using System.Runtime.InteropServices;
public static class Awake {
    [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
Add-Type -TypeDefinition $code
$ES_CONTINUOUS = [uint32]"0x80000000"; $ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
while ($true) {
    [void][Awake]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
    Start-Sleep -Seconds 60
}
