# Export every .docx / .pptx under Project Documentation Guidelines to PDF using Microsoft Office (Windows only).
$dir = Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) "Project Documentation Guidelines"
$word = New-Object -ComObject Word.Application
$word.Visible = $false
foreach ($f in Get-ChildItem $dir -Recurse -Filter *.docx) {
    $doc = $word.Documents.Open($f.FullName, $false, $true)
    $doc.Fields.Update() | Out-Null
    $doc.SaveAs([ref]([IO.Path]::ChangeExtension($f.FullName, ".pdf")), [ref]17)
    $doc.Close([ref]0)
    "pdf: $($f.BaseName).pdf"
}
$word.Quit()
$ppt = New-Object -ComObject PowerPoint.Application
foreach ($f in Get-ChildItem $dir -Recurse -Filter *.pptx) {
    $pres = $ppt.Presentations.Open($f.FullName, $true, $false, $false)
    $pres.SaveAs([IO.Path]::ChangeExtension($f.FullName, ".pdf"), 32)
    $pres.Close()
    "pdf: $($f.BaseName).pdf"
}
$ppt.Quit()
