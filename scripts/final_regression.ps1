$env:PYTHONPATH="$PWD\src"

Write-Host ""
Write-Host "============================================================"
Write-Host "SMART FARM - FINAL 13 CROP REGRESSION TEST"
Write-Host "============================================================"
Write-Host ""

# ------------------------------------------------------------
# Health
# ------------------------------------------------------------

Write-Host "API HEALTH"
Write-Host "------------------------------------------------------------"

try {
    $health = Invoke-RestMethod "http://127.0.0.1:8000/health"
    Write-Host "Status : $($health.status)"
    Write-Host "Service: $($health.service)"
    Write-Host "Version: $($health.version)"
}
catch {
    Write-Host "API HEALTH FAILED"
    exit 1
}

Write-Host ""

# ------------------------------------------------------------
# Expected crops
# ------------------------------------------------------------

$crops = @(
    "apple",
    "banana",
    "bell_pepper",
    "cherry",
    "corn",
    "grape",
    "mango",
    "peach",
    "potato",
    "rice",
    "strawberry",
    "tomato",
    "citrus"
)

# ------------------------------------------------------------
# Registry audit
# ------------------------------------------------------------

Write-Host "CROP REGISTRY"
Write-Host "------------------------------------------------------------"

python -c "from vision.crop_registry import crop_summary; import json; crops=['apple','banana','bell_pepper','cherry','corn','grape','mango','peach','potato','rice','strawberry','tomato','citrus']; [print(json.dumps(crop_summary(c),separators=(',',':'))) for c in crops]"

Write-Host ""
Write-Host "============================================================"
Write-Host "END-TO-END SCANS"
Write-Host "============================================================"
Write-Host ""

$results = @()

foreach ($crop in $crops) {

    Write-Host ""
    Write-Host "------------------------------------------------------------"
    Write-Host "Testing: $crop"
    Write-Host "------------------------------------------------------------"

    # Find a representative image.
    $pattern = switch ($crop) {
        "bell_pepper" { "bell|pepper|capsicum" }
        default       { $crop }
    }

    $candidate = (
        Get-ChildItem data -File -Recurse |
        Where-Object {
            $_.Extension -match "\.(jpg|jpeg|png|bmp|webp)$" -and
            $_.FullName -match $pattern
        } |
        Select-Object -First 1
    )

    if (-not $candidate) {
        Write-Host "NO IMAGE FOUND -> SKIPPED"
        $results += [pscustomobject]@{
            Crop   = $crop
            Status = "SKIPPED"
            Disease = ""
            Nutrient = ""
            PestCount = ""
        }
        continue
    }

    Write-Host "Image: $($candidate.FullName)"

    try {

        $raw = & curl.exe -s -X POST "http://127.0.0.1:8000/scan" `
            -F "image=@$($candidate.FullName)" `
            -F "crop=$crop" `
            -F "sensor_mode=manual" `
            -F "soil_moisture=40" `
            -F "temperature=27" `
            -F "humidity=55" `
            -F "soil_temperature=25" `
            -F "ph=6.5" `
            -F "ec=0.8" `
            -F "pest_confidence=0.25"

        $json = $raw | ConvertFrom-Json

        $disease = $json.vision.disease
        $nutrient = $json.vision.nutrient
        $pests = $json.vision.pests

        Write-Host "Disease : $($disease.available) | $($disease.class) | $($disease.status)"
        Write-Host "Nutrient: $($nutrient.available) | $($nutrient.class) | $($nutrient.status)"
        Write-Host "Pests   : $($json.vision.pest_count)"

        $results += [pscustomobject]@{
            Crop      = $crop
            Status    = "PASS"
            Disease   = if ($disease.available) { "AVAILABLE" } else { "N/A" }
            Nutrient  = if ($nutrient.available) { "AVAILABLE" } else { "N/A" }
            PestCount = $json.vision.pest_count
        }

    }
    catch {

        Write-Host "SCAN FAILED: $($_.Exception.Message)"

        $results += [pscustomobject]@{
            Crop      = $crop
            Status    = "FAILED"
            Disease   = ""
            Nutrient  = ""
            PestCount = ""
        }
    }
}

Write-Host ""
Write-Host ""
Write-Host "============================================================"
Write-Host "FINAL REGRESSION SUMMARY"
Write-Host "============================================================"

$results | Format-Table -AutoSize

$passed = @($results | Where-Object Status -eq "PASS").Count
$failed = @($results | Where-Object Status -eq "FAILED").Count
$skipped = @($results | Where-Object Status -eq "SKIPPED").Count

Write-Host ""
Write-Host "Passed : $passed"
Write-Host "Failed : $failed"
Write-Host "Skipped: $skipped"

if ($failed -eq 0) {
    Write-Host ""
    Write-Host "FINAL REGRESSION: PASSED"
}
else {
    Write-Host ""
    Write-Host "FINAL REGRESSION: FAILED"
}
