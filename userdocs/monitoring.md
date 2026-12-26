# Monitoring

The metrics, health checks, alert rules and dashboards an installation provides, and what each one tells you.

**Status: placeholder.** This document is written as the features it describes are built, and will be complete by the 1.0 release.

## Reading the metrics

The metrics are at `/api/metrics/`, in the Prometheus text format. A signed-in admin can read them, and so can a program with an access token that has the permission `metrics:read`. The operations guide says how to make one, under "Access tokens for machines".

For Prometheus, save the token in a file that only Prometheus can read, and name the file in the scrape configuration:

```yaml
scrape_configs:
  - job_name: sec-generativesearch
    scheme: https
    metrics_path: /api/metrics/
    authorization:
      credentials_file: /etc/prometheus/sec-generativesearch.token
    static_configs:
      - targets: ["<your installation>"]
```

| Answer | What it means |
| --- | --- |
| `401 invalid_token` | The token is wrong, has expired or was revoked. Make a new one. |
| `401 session_required` | The request carried no token. Check the `authorization` part. |
| `429 rate_limited` | More than 120 requests a minute with this token. |
| `503 metrics_unavailable` | The API runs without the metrics package. |
| `503 database_unavailable` | The database cannot be reached, so the token cannot be checked. |
