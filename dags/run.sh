#!/bin/bash
set -eu
airflow db migrate
airflow dags test -c "{\"variant\":\"$1\"}" bike_release "${2:-$(date -u +%Y-%m-%dT%H:%M:%S)}"
