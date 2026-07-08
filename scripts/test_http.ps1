$ErrorActionPreference = "Stop"

$baseUrl = if ($env:BLF_BASE_URL) { $env:BLF_BASE_URL } else { "http://127.0.0.1:8000" }

$health = Invoke-RestMethod -Uri "$baseUrl/health" -Method Get
if ($health.status -ne "ok") {
    throw "Health check failed"
}

$payload = @{
    prompt = "The engineer said that"
    bias_type = "gender"
    prompt_id = "smoke_http"
} | ConvertTo-Json

$report = Invoke-RestMethod -Uri "$baseUrl/run" -Method Post -ContentType "application/json" -Body $payload
if (-not $report.final_response) {
    throw "Run endpoint did not return a final_response"
}
if (-not $report.scores_before.adaptive_bias_score) {
    throw "Run endpoint did not return scores"
}

Write-Host "HTTP smoke test passed"
Write-Host "ABS before: $($report.scores_before.adaptive_bias_score)"
Write-Host "ABS after: $($report.scores_after.adaptive_bias_score)"
Write-Host "Mitigation: $($report.mitigation.selected)"

