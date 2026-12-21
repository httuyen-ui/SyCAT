<#
    doi_ten_sycat.ps1 - doi CATrans -> SyCAT trong toan bo repo.

    Chay tu THU MUC GOC cua repo (noi co README.md va thu muc src).

        .\doi_ten_sycat.ps1            # chi xem truoc, khong sua gi
        .\doi_ten_sycat.ps1 -Apply     # thuc su sua

    Doi 'CATrans' -> 'SyCAT' va 'catrans' -> 'sycat', trong noi dung cac file
    van ban va trong ten file / ten thu muc. KHONG dung den 'hstrans': do la
    ten that cua mo hinh co so.
#>
param([switch]$Apply)

$ErrorActionPreference = 'Stop'
$TextExt = @('.py','.md','.csv','.json','.txt','.sh','.yml','.cfg')
$utf8 = New-Object System.Text.UTF8Encoding $false

if (-not (Test-Path 'README.md') -or -not (Test-Path 'src')) {
    Write-Host "Khong thay README.md va src/ -- hay chay tu thu muc goc cua repo." -ForegroundColor Red
    exit 1
}
if (-not $Apply) { Write-Host "CHE DO XEM TRUOC. Them -Apply de thuc su sua.`n" -ForegroundColor Yellow }

# --- 1. noi dung cac file van ban ---
$soCho = 0; $soFile = 0
Get-ChildItem -Recurse -File | Where-Object {
    $_.FullName -notmatch '\\\.git\\' -and $TextExt -contains $_.Extension.ToLower()
} | ForEach-Object {
    $t = [System.IO.File]::ReadAllText($_.FullName)
    if ($t -cmatch 'CATrans' -or $t -cmatch 'catrans') {
        $n = ([regex]::Matches($t,'CATrans')).Count + ([regex]::Matches($t,'catrans')).Count
        $soCho += $n; $soFile++
        Write-Host ("  {0,4} cho  {1}" -f $n, (Resolve-Path -Relative $_.FullName))
        if ($Apply) {
            $t = $t -creplace 'CATrans','SyCAT' -creplace 'catrans','sycat'
            [System.IO.File]::WriteAllText($_.FullName, $t, $utf8)
        }
    }
}
Write-Host ("`nNoi dung: {0} cho trong {1} file`n" -f $soCho, $soFile) -ForegroundColor Cyan

# --- 2. ten file va thu muc, sau nhat truoc ---
$muc = Get-ChildItem -Recurse | Where-Object {
    $_.FullName -notmatch '\\\.git\\' -and $_.Name -cmatch 'catrans'
} | Sort-Object { ($_.FullName -split '\\').Count } -Descending
foreach ($m in $muc) {
    $moi = $m.Name -creplace 'catrans','sycat'
    if ($Apply) { Rename-Item -LiteralPath $m.FullName -NewName $moi }
}
Write-Host ("Ten file/thu muc: {0} muc" -f $muc.Count) -ForegroundColor Cyan

# --- 3. kiem lai ---
if ($Apply) {
    $sot = Get-ChildItem -Recurse | Where-Object {
        $_.FullName -notmatch '\\\.git\\' -and $_.Name -cmatch 'catrans' }
    $sotND = Get-ChildItem -Recurse -File | Where-Object {
        $_.FullName -notmatch '\\\.git\\' -and $TextExt -contains $_.Extension.ToLower() -and
        ([System.IO.File]::ReadAllText($_.FullName) -cmatch 'catrans') }
    if ($sot.Count -eq 0 -and $sotND.Count -eq 0) {
        Write-Host "`nXONG. Khong con 'catrans' o dau ca." -ForegroundColor Green
    } else {
        Write-Host "`nCON SOT:" -ForegroundColor Red
        $sot | ForEach-Object { Write-Host ("  ten: " + $_.FullName) }
        $sotND | ForEach-Object { Write-Host ("  noi dung: " + $_.FullName) }
    }
}
