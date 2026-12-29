param([Parameter(Mandatory)][int]$Port, [Parameter(Mandatory)][ValidateSet("demo","validation")]$Snapshot)
$ErrorActionPreference = 'Stop'
$bin = (Get-AppxPackage Microsoft.MicrosoftPowerBIDesktop).InstallLocation + '\bin'
[void][Reflection.Assembly]::LoadFrom("$bin\Microsoft.PowerBI.AdomdClient.dll")
$connection = New-Object Microsoft.AnalysisServices.AdomdClient.AdomdConnection("Data Source=localhost:$Port")
$connection.Open()
try {
    $query = $connection.CreateCommand()
    $query.CommandText = Get-Content "$PSScriptRoot/checks.dax" -Raw
    $reader = $query.ExecuteReader()
    $rows = while ($reader.Read()) {
        $row = [ordered]@{}
        for ($i = 0; $i -lt $reader.FieldCount; $i++) {
            $name = $reader.GetName($i).Trim('[]')
            $row[$name] = if ($reader.IsDBNull($i)) { $null } else { $reader.GetValue($i) }
        }
        [PSCustomObject]$row
    }
    $reader.Close()
    if ($rows.Count -ne 303) { throw 'Expected 303 rows. Refresh the report first.' }
    $folder = New-Item -ItemType Directory -Force "$PSScriptRoot/../artifacts/bi"
    $rows | ConvertTo-Json | Set-Content -Encoding UTF8 "$folder/$Snapshot-dax.json"
    $rows[151]
} finally {
    $connection.Close()
}
