param(
    [Parameter(Mandatory = $false)]
    [ValidatePattern("^([01][0-9]|2[0-3]):[0-5][0-9]$")]
    [string]$Time = "08:00"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$TaskName = "ChurnGuard-Daily-Monitoring"
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Python = if (Test-Path $VenvPython) { $VenvPython } else { (Get-Command python -ErrorAction Stop).Source }
$Action = New-ScheduledTaskAction -Execute $Python -Argument (Join-Path $ProjectRoot "monitor_model.py") -WorkingDirectory $ProjectRoot
$Trigger = New-ScheduledTaskTrigger -Daily -At $Time
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Description "Run the ChurnGuard model monitoring evaluation." -Force | Out-Null
Write-Output "Registered scheduled task '$TaskName' at $Time."
