.PHONY: install install-ml test test-ml test-backend test-frontend dev-backend dev-frontend build up down

install:            ## Python + Node dependencies (light: no PyTorch)
	pip install -e ml -r backend/requirements-dev.txt
	cd frontend && npm install

install-ml:         ## PyTorch stack for training/inference/detection
	pip install -e "ml[eval,dev]"

test: test-ml test-backend test-frontend

test-ml:
	cd ml && python -m pytest

test-backend:
	cd backend && python -m pytest

test-frontend:
	cd frontend && npm test

dev-backend:
	python -m uvicorn app.main:create_app --factory --app-dir backend --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

build:
	cd frontend && npm run build

up:
	docker compose up --build -d

down:
	docker compose down
