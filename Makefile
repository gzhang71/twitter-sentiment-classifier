.PHONY: help test lint up down logs stats ingest worker shed shape psql reset demo

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

test:  ## run the test suite (no network, no docker)
	.venv/bin/python -m pytest -q

lint:  ## ruff check
	.venv/bin/python -m ruff check src tests

up:    ## boot db + ingester + worker
	docker compose up --build

down:  ## stop everything and drop the volume
	docker compose down -v

logs:  ## follow worker logs
	docker compose logs -f worker

# --no-deps on the one-off commands: without it `compose run` re-triggers the ingester
# dependency and re-scans the CSV before doing the thing you actually asked for.
stats: ## pipeline state (the query to run on camera)
	docker compose run --rm --no-deps worker stats

ingest: ## re-run the ingester only
	docker compose run --rm --no-deps ingester ingest

worker: ## run a one-off worker
	docker compose run --rm --no-deps worker worker

shed:  ## demo: limiter DROPPING excess load
	docker compose run --rm --no-deps worker loadtest --rate 10 --burst 10 --count 100 --shed

shape: ## demo: limiter SHAPING load to 10/s
	docker compose run --rm --no-deps worker loadtest --rate 10 --burst 10 --count 50

psql:  ## interactive psql
	docker compose exec db psql -U tsc -d tsc

reset: ## reset all tweets to pending so the worker reprocesses them
	docker compose exec db psql -U tsc -d tsc -c \
	  "UPDATE tweets SET status='pending', attempts=0, last_error=NULL;"

demo:  ## full clean run: teardown -> boot -> stats
	docker compose down -v
	docker compose up --build -d
	docker compose logs -f worker
