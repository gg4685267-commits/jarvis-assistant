# One-shot app launcher. Usage:  powershell -File scripts\open.ps1 whatsapp
# Resolves an installed Store/desktop app by fuzzy name and launches it fast.
param([Parameter(Mandatory)][string]$Name)

$alias = @{ whatsapp="WhatsAppDesktop"; wa="WhatsAppDesktop"; phonelink="YourPhone";
            phone="YourPhone"; spotify="SpotifyAB.SpotifyMusic"; store="WindowsStore" }
$q = if ($alias.ContainsKey($Name.ToLower())) { $alias[$Name.ToLower()] } else { $Name }

$pkg = Get-AppxPackage | Where-Object { $_.Name -like "*$q*" -or $_.PackageFamilyName -like "*$q*" } | Select-Object -First 1
if ($pkg) {
  $id = (Get-AppxPackageManifest $pkg).Package.Applications.Application.Id
  Start-Process "shell:AppsFolder\$($pkg.PackageFamilyName)!$id"
  "opened $($pkg.Name)"
} else {
  # fallback: an exe on PATH, a URI, or a shell target
  try { Start-Process $Name; "opened $Name" } catch { "could not find app: $Name" }
}
