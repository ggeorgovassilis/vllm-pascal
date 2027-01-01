#!/usr/bin/env bash
# Pascal (sm_61) RAM weight-offload benchmark harness — ticket #18.
#
# Runs a vllm serve container (with optional UVA / Prefetch offload flags) and
# benchmarks it with `vllm bench serve` from the same image, capturing server
# logs, nvidia-smi VRAM and the bench result JSON. Validated on frankenrig
# (8x P104-100 8 GB, CC 6.1, 4 CPUs, 62 GiB host RAM, PCIe Gen1 x4) with the
# historical #18 branch images `vllm-pascal:18-offload` (1c26e4e62) and
# `vllm-pascal:18-offload-moefix` (d00d3119a). The default `vllm-pascal:5-sm61`
# is the canonical Docker recipe tag; rebuild it from this branch or `main`
# (>= d00d3119a) before use (older images fail the Qwen1.5-MoE phase-2 rows).
#
# See README.md in this directory for the scenario matrix; measured results are
# in the ticket #18 issue comments.
#
# Usage:
#   ./pascal_offload_bench.sh run --tag TAG --port PORT --gpus GPUS \
#       --model DIRNAME --name NAME --util UTIL \
#       [--input-len 16] [--output-len 8] [--num-prompts 4] \
#       [--concurrency 1] [--startup-timeout 1200] [--client-timeout 1200] \
#       [--memlock] -- [extra vllm serve flags...]
#   ./pascal_offload_bench.sh matrix [phase1|phase2|all|TAG...]
#   ./pascal_offload_bench.sh summarize [TAG...]
#
# GPUS is passed to `docker run --gpus`: use `device=0` for TP=1 on GPU0,
# `all` for TP=8 and '"device=0,1,2,3"' (with the double quotes) for TP=4.
# MODEL is a directory under $MODELS (mounted at /models:ro).
#
# Environment:
#   IMG           docker image            (default vllm-pascal:5-sm61; rebuild
#                                         from branch/main >= d00d3119a;
#                                         historical spike images:
#                                         vllm-pascal:18-offload (1c26e4e62),
#                                         vllm-pascal:18-offload-moefix
#                                         (d00d3119a))
#   MODELS        host model directory    (default /data/models)
#   BENCH_DIR     logs/results root       (default $HOME/al18-bench)
#   MIN_FREE_GB   require this much free space on $MODELS before each run
#                                         (default 8)
set -u

IMG="${IMG:-vllm-pascal:5-sm61}"
MODELS="${MODELS:-/data/models}"
BENCH_DIR="${BENCH_DIR:-${HOME}/al18-bench}"
LOGDIR="$BENCH_DIR/logs"
RESDIR="$BENCH_DIR/results"
MIN_FREE_GB="${MIN_FREE_GB:-8}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() { sed -n '2,/^set -u/p' "$0" | sed '$d'; }

# ----------------------------------------------------------------------------
# run: one server + client benchmark scenario
# ----------------------------------------------------------------------------
run_scenario() {
  local tag="" port="" gpus="" model="" name="" util=""
  local in_len=16 out_len=8 prompts=4 conc=1 warmups=0
  local startup_timeout=1200 client_timeout=1200 memlock=0
  local -a extra=() env_extra=()

  while [ $# -gt 0 ]; do
    case "$1" in
      --tag) tag="$2"; shift 2 ;;
      --port) port="$2"; shift 2 ;;
      --gpus) gpus="$2"; shift 2 ;;
      --model) model="$2"; shift 2 ;;
      --name) name="$2"; shift 2 ;;
      --util) util="$2"; shift 2 ;;
      --input-len) in_len="$2"; shift 2 ;;
      --output-len) out_len="$2"; shift 2 ;;
      --num-prompts) prompts="$2"; shift 2 ;;
      --concurrency) conc="$2"; shift 2 ;;
      --warmups) warmups="$2"; shift 2 ;;
      --startup-timeout) startup_timeout="$2"; shift 2 ;;
      --client-timeout) client_timeout="$2"; shift 2 ;;
      --memlock) memlock=1; shift ;;
      --extra-env) env_extra+=(-e "$2"); shift 2 ;;
      --) shift; extra=("$@"); break ;;
      -h|--help) usage; return 0 ;;
      *) echo "unknown argument: $1" >&2; return 2 ;;
    esac
  done
  for v in tag port gpus model name util; do
    if [ -z "${!v}" ]; then
      echo "missing --$v" >&2
      return 2
    fi
  done

  mkdir -p "$LOGDIR" "$RESDIR"
  local free_gb
  free_gb="$(df -BG --output=avail "$MODELS" | tail -1 | tr -dc '0-9')"
  if [ "${free_gb:-0}" -lt "$MIN_FREE_GB" ]; then
    echo "$tag: refusing to run, only ${free_gb}G free on $MODELS (< ${MIN_FREE_GB}G)" >&2
    return 3
  fi

  local cname="al18-bench-$tag" cclient="al18-bench-client-$tag"
  docker rm -f "$cname" "$cclient" >/dev/null 2>&1 || true

  {
    echo "IMG=$IMG TAG=$tag PORT=$port GPUS=$gpus MODEL=$MODELS/$model NAME=$name UTIL=$util"
    echo "BENCH input_len=$in_len output_len=$out_len num_prompts=$prompts concurrency=$conc warmups=$warmups"
    echo "STARTUP_TIMEOUT=$startup_timeout CLIENT_TIMEOUT=$client_timeout MEMLOCK=$memlock"
    printf 'EXTRA_ENV:'; printf ' %q' "${env_extra[@]}"; echo
    printf 'SERVE_ARGS:'; printf ' %q' "${extra[@]}"; echo
  } > "$LOGDIR/$tag.cmd"

  local -a ulimit_args=()
  if [ "$memlock" = "1" ]; then ulimit_args=(--ulimit memlock=-1); fi

  if ! docker run -d --name "$cname" --gpus "$gpus" --network host --shm-size 4g \
      "${ulimit_args[@]}" -e VLLM_WORKER_MULTIPROC_METHOD=spawn "${env_extra[@]}" \
      -v "$MODELS:/models:ro" "$IMG" \
      vllm serve "/models/$model" --served-model-name "$name" \
      --host 127.0.0.1 --port "$port" --dtype half --enforce-eager \
      --max-model-len 2048 --max-num-batched-tokens 256 \
      --gpu-memory-utilization "$util" "${extra[@]}" \
      > "$LOGDIR/$tag.runid" 2>&1; then
    echo "$tag: docker run failed" >&2
    cat "$LOGDIR/$tag.runid" >&2
    return 2
  fi

  local start now code ok=0
  start="$(date +%s)"
  while [ $(( $(date +%s) - start )) -lt "$startup_timeout" ]; do
    if ! docker ps --format '{{.Names}}' | grep -qx "$cname"; then
      echo "$tag: server container exited before /health became ready"
      break
    fi
    code="$(curl -s -o /dev/null -m 2 -w '%{http_code}' "http://127.0.0.1:$port/health" || true)"
    if [ "$code" = "200" ]; then ok=1; break; fi
    sleep 2
  done
  now="$(date +%s)"
  {
    echo "health_ok=$ok"
    echo "startup_seconds=$((now - start))"
  } > "$LOGDIR/$tag.status"

  if [ "$ok" = "1" ]; then
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader \
      > "$LOGDIR/$tag.vram-load.csv"
    free -m > "$LOGDIR/$tag.mem-load.txt"
    local cstart crc
    cstart="$(date +%s)"
    timeout "$client_timeout" docker run --rm --name "$cclient" --network host \
      -v "$MODELS:/models:ro" -v "$RESDIR:/results" "$IMG" \
      vllm bench serve --backend vllm --base-url "http://127.0.0.1:$port" \
        --model "$name" --tokenizer "/models/$model" --dataset-name random \
        --random-input-len "$in_len" --random-output-len "$out_len" \
        --num-prompts "$prompts" --max-concurrency "$conc" --ignore-eos \
        --seed 0 --num-warmups "$warmups" \
        --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 \
        --save-result --result-dir /results --result-filename "$tag.json" \
      > "$LOGDIR/$tag.client.log" 2>&1
    crc=$?
    {
      echo "client_rc=$crc"
      echo "bench_seconds=$(( $(date +%s) - cstart ))"
    } >> "$LOGDIR/$tag.status"
    docker rm -f "$cclient" >/dev/null 2>&1 || true
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader \
      > "$LOGDIR/$tag.vram-run.csv"
    free -m > "$LOGDIR/$tag.mem-run.txt"
  fi

  docker logs "$cname" > "$LOGDIR/$tag.server.log" 2>&1 || true
  docker rm -f "$cname" >/dev/null 2>&1 || true
  echo "DONE $tag health_ok=$ok startup_seconds=$((now - start))"
}

# ----------------------------------------------------------------------------
# matrix: the #18 scenario list (phases 1 = local, 2 = downloaded checkpoints)
# ----------------------------------------------------------------------------
# scenario TAG PORT GPUS MODEL NAME UTIL IN OUT PROMPTS CONC [serve flags...]
# MATRIX_ONLY (space-separated tags) restricts which entries actually run.
scenario() {
  local tag="$1" port="$2" gpus="$3" model="$4" name="$5" util="$6"
  local in_len="$7" out_len="$8" prompts="$9" conc="${10}"
  shift 10
  if [ -n "${MATRIX_ONLY:-}" ]; then
    case " $MATRIX_ONLY " in
      *" $tag "*) ;;
      *) return 0 ;;
    esac
  fi
  echo "=== [$tag] port=$port gpus=$gpus model=$model util=$util input=$in_len output=$out_len prompts=$prompts conc=$conc args: $*"
  run_scenario --tag "$tag" --port "$port" --gpus "$gpus" --model "$model" \
    --name "$name" --util "$util" --input-len "$in_len" --output-len "$out_len" \
    --num-prompts "$prompts" --concurrency "$conc" -- "$@"
}

# scenario_env ENVSPEC TAG PORT GPUS MODEL NAME UTIL IN OUT PROMPTS CONC [serve flags...]
# Same as scenario() but adds a single -e ENVSPEC to the server container.
scenario_env() {
  local envspec="$1" tag="$2" port="$3" gpus="$4" model="$5" name="$6" util="$7"
  local in_len="$8" out_len="$9" prompts="${10}" conc="${11}"
  shift 11
  if [ -n "${MATRIX_ONLY:-}" ]; then
    case " $MATRIX_ONLY " in
      *" $tag "*) ;;
      *) return 0 ;;
    esac
  fi
  echo "=== [$tag] (env $envspec) port=$port gpus=$gpus model=$model util=$util input=$in_len output=$out_len prompts=$prompts conc=$conc args: $*"
  run_scenario --tag "$tag" --port "$port" --gpus "$gpus" --model "$model" \
    --name "$name" --util "$util" --input-len "$in_len" --output-len "$out_len" \
    --num-prompts "$prompts" --concurrency "$conc" --extra-env "$envspec" -- "$@"
}

phase1() {
  local Q3B=Qwen2.5-3B-Instruct
  local GRAN=granite-3.1-3b-a800m-instruct
  # Dense Qwen2.5-3B TP=1: resident baseline, UVA, prefetch (step 2 and step 1)
  scenario q3b-base        18200 device=0 "$Q3B" q3b 0.95 16 8 4 1
  scenario q3b-uva1        18201 device=0 "$Q3B" q3b 0.90 16 8 4 1 --offload-backend uva --cpu-offload-gb 1
  scenario q3b-pref-s2     18202 device=0 "$Q3B" q3b 0.90 16 8 4 1 --offload-backend prefetch --offload-group-size 9 --offload-num-in-group 2 --offload-params gate_up_proj down_proj --offload-prefetch-step 2
  scenario q3b-pref-s1     18203 device=0 "$Q3B" q3b 0.90 16 8 4 1 --offload-backend prefetch --offload-group-size 9 --offload-num-in-group 2 --offload-params gate_up_proj down_proj --offload-prefetch-step 1
  # MoE granite TP=1: resident, UVA all experts, prefetch all experts (short run),
  # and a partial-layer prefetch (group 8 / num 2 = 8 of 32 layers)
  scenario granite-base      18204 device=0 "$GRAN" granite 0.90 16 8 4 1
  scenario granite-uva       18205 device=0 "$GRAN" granite 0.90 16 8 4 1 --offload-backend uva --cpu-offload-gb 7 --cpu-offload-params experts
  scenario granite-pref-all  18206 device=0 "$GRAN" granite 0.90 16 4 2 1 --offload-backend prefetch --offload-group-size 8 --offload-num-in-group 8 --offload-params experts --offload-prefetch-step 2
  scenario granite-pref-part 18207 device=0 "$GRAN" granite 0.90 16 8 4 1 --offload-backend prefetch --offload-group-size 8 --offload-num-in-group 2 --offload-params experts --offload-prefetch-step 2
  # MoE granite TP=8: resident, UVA all experts, prefetch 16/32 layers
  scenario granite-tp8-base  18208 all "$GRAN" granite 0.90 16 8 4 1 --tensor-parallel-size 8
  scenario granite-tp8-uva   18209 all "$GRAN" granite 0.90 16 8 4 1 --tensor-parallel-size 8 --offload-backend uva --cpu-offload-gb 1 --cpu-offload-params experts
  scenario granite-tp8-pref  18210 all "$GRAN" granite 0.90 16 8 4 1 --tensor-parallel-size 8 --offload-backend prefetch --offload-group-size 4 --offload-num-in-group 2 --offload-params experts --offload-prefetch-step 2
  # concurrency 4 on granite TP=8 (batched routing effect)
  scenario granite-tp8-base-c4 18211 all "$GRAN" granite 0.90 16 8 4 4 --tensor-parallel-size 8
  scenario granite-tp8-uva-c4  18212 all "$GRAN" granite 0.90 16 8 4 4 --tensor-parallel-size 8 --offload-backend uva --cpu-offload-gb 1 --cpu-offload-params experts
  scenario granite-tp8-pref-c4 18213 all "$GRAN" granite 0.90 16 4 4 4 --tensor-parallel-size 8 --offload-backend prefetch --offload-group-size 4 --offload-num-in-group 2 --offload-params experts --offload-prefetch-step 2
}

phase2() {
  local Q7B=Qwen2.5-7B-Instruct
  local QMOE=Qwen1.5-MoE-A2.7B-Chat
  # Dense Qwen2.5-7B TP=1 (needs offload to fit 8 GB; resident attempt expected OOM)
  scenario 7b-tp1-resident  18220 device=0 "$Q7B" q7b 0.95 16 4 2 1
  # 4/3 offloads 21/28 MLP layers (8.55 GB) -> 6.24 GiB model + 0.81 GB pool;
  # sampler warmup then OOMs with 157 MiB free (see 7b-tp1-pref-4n3). 4/4
  # offloads all 28 MLP layers (11.4 GB) and leaves room for KV/warmup.
  scenario 7b-tp1-pref-4n3 18234 device=0 "$Q7B" q7b 0.90 16 4 2 1 --offload-backend prefetch --offload-group-size 4 --offload-num-in-group 3 --offload-params gate_up_proj down_proj --offload-prefetch-step 2
  # 28/28 MLP layers offloaded; --max-num-seqs 4 keeps the sampler warmup
  # small (the default 256-request warmup allocates ~0.45 GiB on top of the
  # profiling budget and OOMs with the 0.81 GB static pool present). util 0.80
  # leaves room for the 0.76 GiB static pool, which is not counted in the
  # reported Available KV cache memory (3.44 GiB reported at util 0.90, only
  # ~3.2 GiB actually free -> KV allocation OOM).
  scenario 7b-tp1-pref-s2   18221 device=0 "$Q7B" q7b 0.80 16 4 2 1 --max-num-seqs 4 --offload-backend prefetch --offload-group-size 4 --offload-num-in-group 4 --offload-params gate_up_proj down_proj --offload-prefetch-step 2
  scenario 7b-tp1-uva       18222 device=0 "$Q7B" q7b 0.90 16 4 2 1 --offload-backend uva --cpu-offload-gb 9 --cpu-offload-params gate_up_proj down_proj
  # qwen2 has 28 attention heads / 4 KV heads: TP=8 is rejected (28 % 8 != 0);
  # TP=4 is the largest valid TP and fits resident (4 x 8 GB = 32 GB).
  scenario 7b-tp8-invalid   18233 all "$Q7B" q7b 0.90 16 4 2 1 --tensor-parallel-size 8
  scenario 7b-tp4-base      18223 '"device=0,1,2,3"' "$Q7B" q7b 0.90 16 8 4 1 --tensor-parallel-size 4
  # Qwen1.5-MoE TP=8 (fits resident)
  scenario qmoe-tp8-base  18224 all "$QMOE" qmoe 0.90 16 8 4 1 --tensor-parallel-size 8
  scenario qmoe-tp8-uva   18225 all "$QMOE" qmoe 0.90 16 8 4 1 --tensor-parallel-size 8 --offload-backend uva --cpu-offload-gb 4 --cpu-offload-params experts
  scenario qmoe-tp8-pref  18226 all "$QMOE" qmoe 0.90 16 4 2 1 --tensor-parallel-size 8 --offload-backend prefetch --offload-group-size 1 --offload-num-in-group 1 --offload-params experts --offload-prefetch-step 2
  scenario qmoe-tp8-base-c4 18227 all "$QMOE" qmoe 0.90 16 8 4 4 --tensor-parallel-size 8
  scenario qmoe-tp8-uva-c4  18228 all "$QMOE" qmoe 0.90 16 8 4 4 --tensor-parallel-size 8 --offload-backend uva --cpu-offload-gb 4 --cpu-offload-params experts
  scenario qmoe-tp8-pref-c4 18229 all "$QMOE" qmoe 0.90 16 4 4 4 --tensor-parallel-size 8 --offload-backend prefetch --offload-group-size 1 --offload-num-in-group 1 --offload-params experts --offload-prefetch-step 2
  # Full all-expert pinned prefetch on TP=8 OOMs the 62 GiB host (see README):
  # 2.9 GiB/rank pinned x 8 ranks plus torch's cached host blocks from the
  # post-weight-load re-pinning pushes the node into global OOM. Fallbacks:
  #   * pinned, 12/24 layers (group 2 / num 1) -> ~1.45 GiB/rank pinned
  #   * all 24 layers with pageable CPU storage (DISABLE_PIN_MEMORY=1)
  scenario qmoe-tp8-pref-pin 18235 all "$QMOE" qmoe 0.90 16 4 2 1 --tensor-parallel-size 8 --offload-backend prefetch --offload-group-size 2 --offload-num-in-group 1 --offload-params experts --offload-prefetch-step 2
  scenario_env VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1 qmoe-tp8-pref-nopin 18236 all "$QMOE" qmoe 0.90 16 4 2 1 --tensor-parallel-size 8 --offload-backend prefetch --offload-group-size 1 --offload-num-in-group 1 --offload-params experts --offload-prefetch-step 2
  scenario_env VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1 qmoe-tp8-pref-nopin-c4 18237 all "$QMOE" qmoe 0.90 16 4 4 4 --tensor-parallel-size 8 --offload-backend prefetch --offload-group-size 1 --offload-num-in-group 1 --offload-params experts --offload-prefetch-step 2
  # Qwen1.5-MoE TP=1 (does not fit resident; UVA ~25 GiB pinned, prefetch all experts)
  scenario qmoe-tp1-resident 18230 device=0 "$QMOE" qmoe 0.95 16 2 1 1
  # TP=1 Qwen1.5-MoE: prefill routes nearly all 60 experts per layer
  # (16 tokens x top-4 selections), so keep prompt count at 1 to bound runtime.
  scenario qmoe-tp1-uva      18231 device=0 "$QMOE" qmoe 0.90 16 4 1 1 --offload-backend uva --cpu-offload-gb 25 --cpu-offload-params experts
  # Full pinned all-expert prefetch on TP=1 (23.2 GiB pinned + non-pinned
  # copies + torch's cached pinned blocks) OOM-kills EngineCore on the 62 GiB
  # host; all-expert prefetch with pageable storage and a 12/24-layer pinned
  # fallback are the runnable variants.
  scenario qmoe-tp1-pref     18232 device=0 "$QMOE" qmoe 0.90 16 2 1 1 --offload-backend prefetch --offload-group-size 1 --offload-num-in-group 1 --offload-params experts --offload-prefetch-step 2
  scenario qmoe-tp1-pref-pin 18238 device=0 "$QMOE" qmoe 0.90 16 2 1 1 --offload-backend prefetch --offload-group-size 2 --offload-num-in-group 1 --offload-params experts --offload-prefetch-step 2
  # TP=1 needs all 24 layers offloaded to fit 8 GB VRAM; the 2.08 GB static
  # buffer pool leaves no room for the default 256-request sampler warmup, so
  # cap --max-num-seqs (the benchmark is concurrency 1).
  # The 2.08 GB/tp1 static pool is not fully accounted in the KV profiling
  # budget (KV reported 3.49 GiB at util 0.90 but only ~2 GiB was actually
  # free), so use util 0.70 here to keep KV allocation + sampler warmup inside
  # the real free memory.
  scenario_env VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1 qmoe-tp1-pref-nopin 18239 device=0 "$QMOE" qmoe 0.70 16 2 1 1 --max-num-seqs 4 --offload-backend prefetch --offload-group-size 1 --offload-num-in-group 1 --offload-params experts --offload-prefetch-step 2
}

matrix() {
  local what="${1:-all}"
  shift || true
  case "$what" in
    phase1|phase2|all)
      MATRIX_ONLY="$*"
      export MATRIX_ONLY
      case "$what" in
        phase1) phase1 ;;
        phase2) phase2 ;;
        all) phase1; phase2 ;;
      esac
      unset MATRIX_ONLY
      ;;
    *)
      # explicit tag(s): run only those entries (searched across both phases)
      MATRIX_ONLY="$what $*"
      export MATRIX_ONLY
      phase1
      phase2
      unset MATRIX_ONLY
      ;;
  esac
}

summarize() {
  python3 "$SCRIPT_DIR/summarize.py" "$BENCH_DIR" "$@"
}

dispatch() {
  local cmd="${1:-}"
  [ $# -gt 0 ] && shift
  case "$cmd" in
    run) run_scenario "$@" ;;
    matrix) matrix "$@" ;;
    summarize) summarize "$@" ;;
    -h|--help|help|"") usage ;;
    *) echo "unknown command: $cmd" >&2; usage; return 2 ;;
  esac
}

dispatch "$@"
