# Aurora Cloud Services: API Limits and Developer Guide

## Rate limits
Rate limits per minute: Starter 60 requests, Growth 600 requests, Enterprise 6,000 requests.
Requests over the limit receive HTTP 429 with a Retry-After header.

## Requests
The maximum request payload is 5 MB. Requests time out after 30 seconds.
Paginated endpoints return 50 items by default and up to 200 items per page.

## API keys
Each project can have up to 5 API keys. Rotating keys every 90 days is recommended.

## Webhooks
Failed webhook deliveries are retried 3 times with exponential backoff: after 1 minute, 5 minutes and 30 minutes.
