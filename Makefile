.PHONY: install run quickstart test test-ui i18n demo-check demo-audio lab clean help check-docs check-public check-ui

# Same commands on every OS; the real work lives in scripts/setup.py.
ifeq ($(OS),Windows_NT)
    VENV_PY = .venv\Scripts\python.exe
    PYTHON ?= python
else
    VENV_PY = .venv/bin/python
    PYTHON ?= python3
endif

install: ## Venv + deps + .env + certs + Piper voices + MT models (add DEV=1 for test deps).
	$(PYTHON) scripts/setup.py $(if $(DEV),--dev,)

run: ## Run the server on http://localhost:8000 (loopback only; BP_HOST=0.0.0.0 for LAN; BP_HTTPS=1 for HTTPS). PRESET=mac|nvidia|cpu loads presets/<name>.env (not on Windows).
	@if [ -n "$(PRESET)" ]; then set -a; . ./presets/$(PRESET).env; set +a; fi; $(VENV_PY) app.py

quickstart: ## One-command plug-and-play: idempotent install (models + venv) then start the server. Defaults to mac; override PRESET=nvidia|cpu. Safe to re-run.
	$(MAKE) install
	@if [ -z "$(PRESET)" ]; then \
		if [ "$$(uname -s)" = "Darwin" ]; then PRESET=mac; \
		elif command -v nvidia-smi >/dev/null 2>&1; then PRESET=nvidia; \
		else PRESET=cpu; fi; \
		echo "==> Detected profile: $$PRESET"; \
	fi; \
	$(MAKE) run PRESET=$$PRESET

test: ## Run the backend test suite.
	export BP_DISABLE_RATE_LIMIT=1; $(VENV_PY) -m pytest test/hardware_test.py test/hardware_scan_tests.py test/vad_tests.py test/mt_model_tests.py test/backend_api_tests.py test/guest_session_tests.py test/voice_reference_tests.py test/strategy_tests.py test/security_tests.py test/operator_tests.py test/config_tests.py test/readiness_regression_test.py test/language_evidence_test.py test/incremental_tests.py test/crossfade_tests.py test/lag_trace_tests.py test/ui_manifest_test.py test/prosody_tests.py test/mlx_guard_tests.py test/onnx_parakeet_words_test.py test/setup_plan_test.py test/tts_route_registry_test.py test/cuda_libs_test.py test/room_tests.py test/voxtral_stream_tests.py test/voxtral_vllm_tests.py test/omni_pace_tests.py test/room_join_tests.py test/catalog_tests.py test/provider_reply_tests.py test/integration_doc_tests.py test/fish_adapter_tests.py test/ready_tests.py test/e2e_live_test.py test/provider_contract_tests.py test/strategy_language_tests.py test/zonos3_adapter_tests.py test/model_watch_tests.py test/selftest_route_tests.py test/launcher_tests.py -q


check-public: ## Check tracked text for private project framing.
	$(PYTHON) scripts/check_public_tree.py

check-ui: ## Design-system gate: no hardcoded color/space/type/radius/motion in Live and Models CSS; token contrast.
	python3 scripts/lint_tokens.py

check-docs: ## Fail if a number quoted in the docs differs from the saved benchmark receipt (<!-- claim:ID -->value<!-- /claim -->).
	$(PYTHON) scripts/check_readme_claims.py

i18n: ## Interface translations: coverage per locale, then check the generated manifests are fresh.
	$(PYTHON) scripts/i18n_tool.py coverage
	$(PYTHON) scripts/ui_manifest.py --check

test-ui: ## Playback lifecycle tests (optional developer Node runtime; not needed to run BP).
	node --test test/session_playback_test.cjs

demo-check: ## Pre-flight the live demo (assets + the server running on http://localhost:8000).
	python3 scripts/demo_preflight.py --server

demo-audio: ## Process FILE through local pipeline; set SRC/TGT, optional SECONDS=12 VOICE=generic|personal.
	@test -n "$(FILE)" || (echo "Usage: make demo-audio FILE=speaker_voices/clip.m4a SRC=en TGT=sk [SECONDS=12] [VOICE=generic]"; exit 2)
	@test -n "$(SRC)" || (echo "Set SRC=en or SRC=sk"; exit 2)
	@test -n "$(TGT)" || (echo "Set TGT=en or TGT=sk"; exit 2)

lab: ## Private local Voice Lab shell, http://localhost:8080/lab.html; never share this server.
	$(VENV_PY) -m http.server 8080 --bind 127.0.0.1 -d ui/voice-lab

clean: ## Remove generated models, certs, venv and caches (never touches speaker_voices/).
	$(PYTHON) -c "import shutil,pathlib;[shutil.rmtree(p,ignore_errors=True) for p in ('.venv','.venv-convert','ct2_models','certs','node_modules','.pytest_cache')];[shutil.rmtree(p,ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"

help: ## Show this help.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'
