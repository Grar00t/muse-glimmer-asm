AS := as
LD := ld
PY ?= $(shell [ -x "$(HOME)/venvs/model-shard/bin/python" ] && echo "$(HOME)/venvs/model-shard/bin/python" || echo python3)

Q2_BIN     := build/mg-q2-dequant
IQ2S_BIN   := build/mg-iq2s-dequant
IQ2XS_BIN  := build/mg-iq2xs-dequant
IQ3S_BIN   := build/mg-iq3s-dequant
LAYER0_BIN := build/mg-layer0
RUN_BIN    := build/mg-run
BINS       := $(Q2_BIN) $(IQ2S_BIN) $(IQ2XS_BIN) $(IQ3S_BIN) $(LAYER0_BIN) $(RUN_BIN)

GEN_TABLES := build/mg_kmask_iq2xs.s build/mg_ksigns_iq2xs.s build/mg_iq2xs_grid.s build/mg_iq2s_grid.s build/mg_iq3s_grid.s build/mg_kvalues_iq4nl.s build/mg_iq_tables.s build/mg_iq_tables.json

.PHONY: all verify xray autopsy atlas clean

all: $(BINS)

build/fp16.o: asm/common/fp16.s
	@mkdir -p build
	$(AS) --64 $< -o $@

build/dequant_lib.o: asm/common/dequant_lib.s
	@mkdir -p build
	$(AS) --64 $< -o $@

build/q2_0.o: asm/kernels/q2_0.s
	@mkdir -p build
	$(AS) --64 $< -o $@

$(Q2_BIN): build/q2_0.o build/fp16.o
	$(LD) --build-id=none -z noexecstack $^ -o $@

$(GEN_TABLES): tools/gen_iq_tables.py
	@mkdir -p build
	$(PY) tools/gen_iq_tables.py

build/mg_kmask_iq2xs.o: build/mg_kmask_iq2xs.s
	$(AS) --64 $< -o $@

build/mg_ksigns_iq2xs.o: build/mg_ksigns_iq2xs.s
	$(AS) --64 $< -o $@

build/mg_iq2xs_grid.o: build/mg_iq2xs_grid.s
	$(AS) --64 $< -o $@

build/mg_iq2s_grid.o: build/mg_iq2s_grid.s
	$(AS) --64 $< -o $@

build/mg_iq3s_grid.o: build/mg_iq3s_grid.s
	$(AS) --64 $< -o $@

build/mg_iq_tables.o: build/mg_iq_tables.s
	$(AS) --64 $< -o $@

build/iq2_s.o: asm/kernels/iq2_s.s
	@mkdir -p build
	$(AS) --64 $< -o $@

build/iq2_xs.o: asm/kernels/iq2_xs.s
	@mkdir -p build
	$(AS) --64 $< -o $@

build/iq3_s.o: asm/kernels/iq3_s.s
	@mkdir -p build
	$(AS) --64 $< -o $@

build/muse_layer_run.o: asm/models/muse_glimmer/layer_run.s
	@mkdir -p build
	$(AS) --64 $< -o $@

build/muse_run.o: asm/models/muse_glimmer/run.s
	@mkdir -p build
	$(AS) --64 $< -o $@

$(IQ2S_BIN): build/iq2_s.o build/fp16.o build/mg_iq2s_grid.o build/mg_kmask_iq2xs.o
	$(LD) --build-id=none -z noexecstack $^ -o $@

$(IQ2XS_BIN): build/iq2_xs.o build/fp16.o build/mg_iq2xs_grid.o build/mg_ksigns_iq2xs.o build/mg_kmask_iq2xs.o
	$(LD) --build-id=none -z noexecstack $^ -o $@

$(IQ3S_BIN): build/iq3_s.o build/fp16.o build/mg_iq3s_grid.o build/mg_kmask_iq2xs.o
	$(LD) --build-id=none -z noexecstack $^ -o $@

$(LAYER0_BIN): build/muse_layer_run.o build/dequant_lib.o build/fp16.o build/mg_iq_tables.o
	$(LD) --build-id=none -z noexecstack $^ -o $@

$(RUN_BIN): build/muse_run.o build/dequant_lib.o build/fp16.o build/mg_iq_tables.o
	$(LD) --build-id=none -z noexecstack $^ -o $@

verify: all
	@rm -rf /tmp/mg_repro_dir && mkdir -p /tmp/mg_repro_dir; \
	$(AS) --64 asm/common/fp16.s -o /tmp/mg_repro_dir/fp16.o && \
	$(AS) --64 asm/kernels/q2_0.s -o /tmp/mg_repro_dir/q2_0.o && \
	$(LD) --build-id=none -z noexecstack /tmp/mg_repro_dir/q2_0.o /tmp/mg_repro_dir/fp16.o -o /tmp/mg_repro_dir/mg-q2-dequant && \
	$(AS) --64 build/mg_kmask_iq2xs.s -o /tmp/mg_repro_dir/mg_kmask_iq2xs.o && \
	$(AS) --64 build/mg_ksigns_iq2xs.s -o /tmp/mg_repro_dir/mg_ksigns_iq2xs.o && \
	$(AS) --64 build/mg_iq2xs_grid.s -o /tmp/mg_repro_dir/mg_iq2xs_grid.o && \
	$(AS) --64 build/mg_iq2s_grid.s -o /tmp/mg_repro_dir/mg_iq2s_grid.o && \
	$(AS) --64 build/mg_iq3s_grid.s -o /tmp/mg_repro_dir/mg_iq3s_grid.o && \
	$(AS) --64 build/mg_iq_tables.s -o /tmp/mg_repro_dir/mg_iq_tables.o && \
	$(AS) --64 asm/kernels/iq2_s.s -o /tmp/mg_repro_dir/iq2_s.o && \
	$(LD) --build-id=none -z noexecstack /tmp/mg_repro_dir/iq2_s.o /tmp/mg_repro_dir/fp16.o /tmp/mg_repro_dir/mg_iq2s_grid.o /tmp/mg_repro_dir/mg_kmask_iq2xs.o -o /tmp/mg_repro_dir/mg-iq2s-dequant && \
	$(AS) --64 asm/kernels/iq2_xs.s -o /tmp/mg_repro_dir/iq2_xs.o && \
	$(LD) --build-id=none -z noexecstack /tmp/mg_repro_dir/iq2_xs.o /tmp/mg_repro_dir/fp16.o /tmp/mg_repro_dir/mg_iq2xs_grid.o /tmp/mg_repro_dir/mg_ksigns_iq2xs.o /tmp/mg_repro_dir/mg_kmask_iq2xs.o -o /tmp/mg_repro_dir/mg-iq2xs-dequant && \
	$(AS) --64 asm/kernels/iq3_s.s -o /tmp/mg_repro_dir/iq3_s.o && \
	$(LD) --build-id=none -z noexecstack /tmp/mg_repro_dir/iq3_s.o /tmp/mg_repro_dir/fp16.o /tmp/mg_repro_dir/mg_iq3s_grid.o /tmp/mg_repro_dir/mg_kmask_iq2xs.o -o /tmp/mg_repro_dir/mg-iq3s-dequant && \
	$(AS) --64 asm/common/dequant_lib.s -o /tmp/mg_repro_dir/dequant_lib.o && \
	$(AS) --64 asm/models/muse_glimmer/layer_run.s -o /tmp/mg_repro_dir/muse_layer_run.o && \
	$(LD) --build-id=none -z noexecstack /tmp/mg_repro_dir/muse_layer_run.o /tmp/mg_repro_dir/dequant_lib.o /tmp/mg_repro_dir/fp16.o /tmp/mg_repro_dir/mg_iq_tables.o -o /tmp/mg_repro_dir/mg-layer0 && \
	$(AS) --64 asm/models/muse_glimmer/run.s -o /tmp/mg_repro_dir/muse_run.o && \
	$(LD) --build-id=none -z noexecstack /tmp/mg_repro_dir/muse_run.o /tmp/mg_repro_dir/dequant_lib.o /tmp/mg_repro_dir/fp16.o /tmp/mg_repro_dir/mg_iq_tables.o -o /tmp/mg_repro_dir/mg-run; \
	for b in mg-q2-dequant mg-iq2s-dequant mg-iq2xs-dequant mg-iq3s-dequant mg-layer0 mg-run; do \
	  s1=$$(sha256sum build/$$b | awk '{print $$1}'); \
	  s2=$$(sha256sum /tmp/mg_repro_dir/$$b | awk '{print $$1}'); \
	  if readelf -d build/$$b 2>/dev/null | grep -q "(NEEDED)"; then \
	    echo "FAIL $$b has dynamic dependencies" >&2; rm -rf /tmp/mg_repro_dir; exit 1; \
	  fi; \
	  if [ "$$s1" = "$$s2" ]; then \
	    printf "REPRODUCIBLE_ELF %-16s=PASS bytes=%s sha256=%s\n" "$$b" "$$(wc -c < build/$$b)" "$$s1"; \
	  else \
	    echo "REPRODUCIBLE_ELF $$b=FAIL s1=$$s1 s2=$$s2" >&2; rm -rf /tmp/mg_repro_dir; exit 1; \
	  fi; \
	done; \
	rm -rf /tmp/mg_repro_dir
	@for b in $(BINS); do printf "%s: " "$$b"; ldd $$b 2>&1 || true; done
	$(PY) tests/verify_q2_0.py
	$(PY) tests/verify_iq2_s.py
	$(PY) tests/verify_iq2_xs.py
	$(PY) tests/verify_iq3_s.py
	$(PY) tests/verify_layer0_fp64.py
	$(PY) tests/verify_run_fp64.py
	$(PY) tests/verify_fused_dot.py
	$(PY) tests/test_swa_wrap.py
	$(PY) tests/test_dissect.py
	$(PY) tests/verify_k_iq_extra.py

xray: all
	@for b in $(BINS); do \
	  printf "\n=== X-RAY %s (%s bytes) ===\n" "$$b" "$$(wc -c < "$$b")"; \
	  ldd "$$b" 2>&1 || true; \
	  readelf -l "$$b" | sed -n '/Program Headers:/,/^$$/p'; \
	done
	@printf "\n=== mg-layer0 AVX2/FMA dot_avx2 disassembly ===\n"
	@objdump -d -M intel $(LAYER0_BIN) | awk '/<dot_avx2>:/,/^$$/'

autopsy:
	$(PY) tools/mg_dissect.py --llama-cpp-audit

atlas:
	@cat docs/ATLAS.md

clean:
	rm -rf build tests/__pycache__
