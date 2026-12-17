#!/bin/bash
# Раннер тестов U-Ray.
# Ищет tests/*.ur, гоняет через uray, сравнивает с tests/*.expected.
#
# Флаги:
#   --fast  — пропустить ML-тесты (ml_*), только быстрые

set -u

URAY_DIR="$(cd "$(dirname "$0")" && pwd)"
TESTS_DIR="$URAY_DIR/tests"
PASS=0
FAIL=0
FAST=0

for arg in "$@"; do
    case "$arg" in
        --fast) FAST=1 ;;
    esac
done

if [ ! -d "$TESTS_DIR" ]; then
    echo "Нет папки tests/"
    exit 1
fi

for ur in "$TESTS_DIR"/*.ur; do
    [ -e "$ur" ] || continue
    base="$(basename "$ur" .ur)"
    if [ "$FAST" -eq 1 ] && [[ "$base" == ml_* ]]; then
        continue
    fi
    expected="$TESTS_DIR/$base.expected"
    if [ ! -f "$expected" ]; then
        echo "SKIP $base (нет .expected)"
        continue
    fi
    actual="$("$URAY_DIR/uray" "$ur" 2>&1)"
    status=$?
    actual="${actual//$'\r'/}"
    if [ "$status" -eq 0 ] && [ "$actual" == "$(cat "$expected")" ]; then
        echo "PASS $base"
        PASS=$((PASS + 1))
    else
        echo "FAIL $base"
        if [ "$status" -ne 0 ]; then
            echo "--- exit status ---"
            echo "$status"
        fi
        echo "--- expected ---"
        cat "$expected"
        echo "--- actual ---"
        echo "$actual"
        echo "---------------"
        FAIL=$((FAIL + 1))
    fi
done

if (cd "$URAY_DIR" && python3 -m unittest discover \
    -s "$TESTS_DIR" -p 'test_*.py'); then
    echo "PASS pytorch_export_unit"
    PASS=$((PASS + 1))
else
    echo "FAIL pytorch_export_unit"
    FAIL=$((FAIL + 1))
fi

check_cli() {
    name="$1"
    actual="$2"
    expected="$3"
    if [ "$actual" == "$expected" ]; then
        echo "PASS $name"
        PASS=$((PASS + 1))
    else
        echo "FAIL $name"
        echo "--- expected ---"
        printf '%s\n' "$expected"
        echo "--- actual ---"
        printf '%s\n' "$actual"
        FAIL=$((FAIL + 1))
    fi
}

check_cli "cli_version" "$("$URAY_DIR/uray" --version 2>&1)" "U-Ray 0.1.0"

help_output="$("$URAY_DIR/uray" --help 2>&1)"
if [[ "$help_output" == *"--backend"* \
    && "$help_output" == *"--repl"* \
    && "$help_output" == *"uray fmt"* \
    && "$help_output" == *"uray check"* \
    && "$help_output" == *"uray profile"* \
    && "$help_output" == *"uray gpu active"* \
    && "$help_output" == *"uray doctor"* ]]; then
    echo "PASS cli_help"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_help"
    echo "$help_output"
    FAIL=$((FAIL + 1))
fi

repl_output="$(
    printf 'func add(a, b) {\n    return a + b\n}\nadd(2, 3)\n' \
        | "$URAY_DIR/uray" --repl 2>&1
)"
check_cli "cli_repl" "$repl_output" "5"

stdin_repl_output="$(
    printf '2 + 2\n' | "$URAY_DIR/uray" 2>&1
)"
check_cli "cli_stdin_repl" "$stdin_repl_output" "4"

grouped_conv2d_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/grouped_conv2d.ur" \
        --backend=native 2>&1
)"
check_cli "cli_grouped_conv2d" "$grouped_conv2d_output" \
    "Grouped Conv2D: <Tensor shape=[1, 4, 3, 3]>"

conv3d_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/conv3d_volume.ur" \
        --backend=native 2>&1
)"
check_cli "cli_conv3d" "$conv3d_output" \
    "Conv3D output: <Tensor shape=[1, 2, 2, 2, 2]>"

pooling3d_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/pooling3d_volume.ur" \
        --backend=native 2>&1
)"
check_cli "cli_pooling3d" "$pooling3d_output" \
    "Pool3D output: <Tensor shape=[1, 1, 2, 2, 2]>"

conv_transpose2d_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/conv_transpose2d.ur" \
        --backend=native 2>&1
)"
check_cli "cli_conv_transpose2d" "$conv_transpose2d_output" \
    "ConvTranspose2D output: <Tensor shape=[1, 2, 4, 4]>"

conv_transpose1d_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/conv_transpose1d.ur" \
        --backend=native 2>&1
)"
check_cli "cli_conv_transpose1d" "$conv_transpose1d_output" \
    "ConvTranspose1D output: <Tensor shape=[1, 2, 6]>"

conv_transpose3d_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/conv_transpose3d.ur" \
        --backend=native 2>&1
)"
check_cli "cli_conv_transpose3d" "$conv_transpose3d_output" \
    "ConvTranspose3D output: <Tensor shape=[1, 2, 5, 2, 2]>"

upsample_nearest2d_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/upsample_nearest2d.ur" \
        --backend=native 2>&1
)"
check_cli "cli_upsample_nearest2d" "$upsample_nearest2d_output" \
    "Nearest upsample output: <Tensor shape=[1, 4, 6]>"

upsample_nearest1d_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/upsample_nearest1d.ur" \
        --backend=native 2>&1
)"
check_cli "cli_upsample_nearest1d" "$upsample_nearest1d_output" \
    "Nearest 1D upsample output: <Tensor shape=[1, 6]>"

upsample_nearest3d_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/upsample_nearest3d.ur" \
        --backend=native 2>&1
)"
check_cli "cli_upsample_nearest3d" "$upsample_nearest3d_output" \
    "Nearest 3D upsample output: <Tensor shape=[1, 2, 1, 4]>"

upsample_bilinear2d_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/upsample_bilinear2d.ur" \
        --backend=native 2>&1
)"
check_cli "cli_upsample_bilinear2d" "$upsample_bilinear2d_output" \
    "Bilinear upsample output: <Tensor shape=[1, 4, 4]>"

upsample_trilinear3d_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/upsample_trilinear3d.ur" \
        --backend=native 2>&1
)"
check_cli "cli_upsample_trilinear3d" "$upsample_trilinear3d_output" \
    "Trilinear upsample output: <Tensor shape=[1, 4, 4, 4]>"

vae_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/vae_reparameterization.ur" 2>&1
)"
if [[ "$vae_output" == *"VAE KL:"* ]] && \
    [[ "$vae_output" == *"Mean gradient:"* ]]; then
    echo "PASS cli_vae_reparameterization"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_vae_reparameterization"
    echo "$vae_output"
    FAIL=$((FAIL + 1))
fi

vae_train_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/vae_train.ur" \
        --backend=native 2>&1
)"
if [[ "$vae_train_output" == *"VAE train final loss:"* ]] && \
    [[ "$vae_train_output" == *"VAE loss decreased: true"* ]]; then
    echo "PASS cli_vae_train"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_vae_train"
    echo "$vae_train_output"
    FAIL=$((FAIL + 1))
fi

diffusion_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/diffusion_forward.ur" 2>&1
)"
if [[ "$diffusion_output" == *"Forward process sum:"* ]] && \
    [[ "$diffusion_output" == *"Noise gradient:"* ]] && \
    [[ "$diffusion_output" == *"Cosine alpha bar final:"* ]] && \
    [[ "$diffusion_output" == *"Reverse step sum:"* ]] && \
    [[ "$diffusion_output" == *"Predicted-noise gradient:"* ]]; then
    echo "PASS cli_diffusion_forward"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_diffusion_forward"
    echo "$diffusion_output"
    FAIL=$((FAIL + 1))
fi

diffusion_train_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/diffusion_train.ur" \
        --backend=native 2>&1
)"
if [[ "$diffusion_train_output" == *"Diffusion noise loss decreased: true"* ]] && \
    [[ "$diffusion_train_output" == *"Generated sample:"* ]]; then
    echo "PASS cli_diffusion_train"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_diffusion_train"
    echo "$diffusion_train_output"
    FAIL=$((FAIL + 1))
fi

rbf_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/rbf_features.ur" \
        --backend=native 2>&1
)"
if [[ "$rbf_output" == *"RBF feature sum:"* ]] && \
    [[ "$rbf_output" == *"Center gradient:"* ]]; then
    echo "PASS cli_rbf_features"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_rbf_features"
    echo "$rbf_output"
    FAIL=$((FAIL + 1))
fi

rbf_xor_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/rbf_xor.ur" \
        --backend=native 2>&1
)"
if [[ "$rbf_xor_output" == *"RBF XOR accuracy: 1.0"* ]]; then
    echo "PASS cli_rbf_xor"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_rbf_xor"
    echo "$rbf_xor_output"
    FAIL=$((FAIL + 1))
fi

som_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/som_train.ur" 2>&1
)"
if [[ "$som_output" == *"SOM BMU:"* ]] && \
    [[ "$som_output" == *"SOM codebook:"* ]]; then
    echo "PASS cli_som_train"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_som_train"
    echo "$som_output"
    FAIL=$((FAIL + 1))
fi

pnn_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/pnn_classify.ur" 2>&1
)"
if [[ "$pnn_output" == *"PNN predicted class: 0"* ]]; then
    echo "PASS cli_pnn_classify"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_pnn_classify"
    echo "$pnn_output"
    FAIL=$((FAIL + 1))
fi

gng_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/gng_train.ur" 2>&1
)"
if [[ "$gng_output" == *"GNG nodes:"* ]] && \
    [[ "$gng_output" == *"GNG edges:"* ]]; then
    echo "PASS cli_gng_train"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_gng_train"
    echo "$gng_output"
    FAIL=$((FAIL + 1))
fi

elm_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/elm_xor.ur" 2>&1
)"
if [[ "$elm_output" == *"ELM XOR predictions:"* ]] && \
    [[ "$elm_output" == *"ELM XOR class: 1"* ]]; then
    echo "PASS cli_elm_xor"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_elm_xor"
    echo "$elm_output"
    FAIL=$((FAIL + 1))
fi

art1_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/art1_cluster.ur" 2>&1
)"
if [[ "$art1_output" == *"ART1 category:"* ]] && \
    [[ "$art1_output" == *"ART1 prototypes:"* ]]; then
    echo "PASS cli_art1_cluster"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_art1_cluster"
    echo "$art1_output"
    FAIL=$((FAIL + 1))
fi

hopfield_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/hopfield_recall.ur" 2>&1
)"
if [[ "$hopfield_output" == *"Hopfield recalled: [1, 1, 1, -1]"* ]] && \
    [[ "$hopfield_output" == *"Hopfield energy:"* ]]; then
    echo "PASS cli_hopfield_recall"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_hopfield_recall"
    echo "$hopfield_output"
    FAIL=$((FAIL + 1))
fi

flow_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/affine_coupling.ur" 2>&1
)"
if [[ "$flow_output" == *"Flow transformed:"* ]] && \
    [[ "$flow_output" == *"Flow restored:"* ]]; then
    echo "PASS cli_affine_coupling"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_affine_coupling"
    echo "$flow_output"
    FAIL=$((FAIL + 1))
fi

flow_train_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/flow_train.ur" 2>&1
)"
if [[ "$flow_train_output" == *"Flow generated base sample shape:"* ]]; then
    echo "PASS cli_flow_train"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_flow_train"
    echo "$flow_train_output"
    FAIL=$((FAIL + 1))
fi

realnvp_train_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/realnvp_train.ur" 2>&1
)"
if [[ "$realnvp_train_output" == *"RealNVP generated sample shape:"* ]]; then
    echo "PASS cli_realnvp_train"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_realnvp_train"
    echo "$realnvp_train_output"
    FAIL=$((FAIL + 1))
fi

maf_train_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/maf_train.ur" 2>&1
)"
if [[ "$maf_train_output" == *"MAF generated sample shape:"* ]]; then
    echo "PASS cli_maf_train"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_maf_train"
    echo "$maf_train_output"
    FAIL=$((FAIL + 1))
fi

glow_train_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/glow_mix_train.ur" 2>&1
)"
if [[ "$glow_train_output" == *"Glow generated sample shape:"* ]]; then
    echo "PASS cli_glow_mix_train"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_glow_mix_train"
    echo "$glow_train_output"
    FAIL=$((FAIL + 1))
fi

actnorm_train_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/actnorm_train.ur" 2>&1
)"
if [[ "$actnorm_train_output" == *"ActNorm generated sample shape:"* ]]; then
    echo "PASS cli_actnorm_train"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_actnorm_train"
    echo "$actnorm_train_output"
    FAIL=$((FAIL + 1))
fi

glow_spatial_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/glow_spatial_train.ur" 2>&1
)"
if [[ "$glow_spatial_output" == *"Spatial Glow generated shape:"* ]]; then
    echo "PASS cli_glow_spatial_train"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_glow_spatial_train"
    echo "$glow_spatial_output"
    FAIL=$((FAIL + 1))
fi

glow_multilevel_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/glow_multilevel_train.ur" 2>&1
)"
if [[ "$glow_multilevel_output" == *"Two-level Glow generated shape:"* ]]; then
    echo "PASS cli_glow_multilevel_train"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_glow_multilevel_train"
    echo "$glow_multilevel_output"
    FAIL=$((FAIL + 1))
fi

glow_conv_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/glow_conv_coupling.ur" 2>&1
)"
if [[ "$glow_conv_output" == *"Conv coupling roundtrip MSE:"* ]] && \
    [[ "$glow_conv_output" == *"Convolutional Glow generated shape:"* ]]; then
    echo "PASS cli_glow_conv_coupling"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_glow_conv_coupling"
    echo "$glow_conv_output"
    FAIL=$((FAIL + 1))
fi

memory_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/memory_network.ur" 2>&1
)"
if [[ "$memory_output" == *"Memory attention weights:"* ]] && \
    [[ "$memory_output" == *"Memory matrix shape:"* ]]; then
    echo "PASS cli_memory_network"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_memory_network"
    echo "$memory_output"
    FAIL=$((FAIL + 1))
fi

memory_links_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/memory_temporal_links.ur" 2>&1
)"
if [[ "$memory_links_output" == *"Temporal link shape: [2, 2]"* ]] && \
    [[ "$memory_links_output" == *"Forward traversal mass:"* ]] && \
    [[ "$memory_links_output" == *"Mixed read weights shape: [2]"* ]]; then
    echo "PASS cli_memory_temporal_links"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_memory_temporal_links"
    echo "$memory_links_output"
    FAIL=$((FAIL + 1))
fi

memory_allocation_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/memory_allocation.ur" 2>&1
)"
if [[ "$memory_allocation_output" == *"Memory usage shape: [3]"* ]] && \
    [[ "$memory_allocation_output" == *"Memory allocation shape: [3]"* ]]; then
    echo "PASS cli_memory_allocation"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_memory_allocation"
    echo "$memory_allocation_output"
    FAIL=$((FAIL + 1))
fi

spiking_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/spiking_lif.ur" 2>&1
)"
if [[ "$spiking_output" == *"LIF spike count:"* ]] && \
    [[ "$spiking_output" == *"LIF final membrane shape:"* ]]; then
    echo "PASS cli_spiking_lif"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_spiking_lif"
    echo "$spiking_output"
    FAIL=$((FAIL + 1))
fi

stdp_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/spiking_stdp.ur" 2>&1
)"
if [[ "$stdp_output" == *"STDP weight shape: [2, 2]"* ]] && \
    [[ "$stdp_output" == *"STDP total weight:"* ]]; then
    echo "PASS cli_spiking_stdp"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_spiking_stdp"
    echo "$stdp_output"
    FAIL=$((FAIL + 1))
fi

ssm_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/ssm_scan.ur" 2>&1
)"
if [[ "$ssm_output" == *"SSM output shape: [4, 1]"* ]] && \
    [[ "$ssm_output" == *"SSM final-state shape: [1]"* ]]; then
    echo "PASS cli_ssm_scan"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_ssm_scan"
    echo "$ssm_output"
    FAIL=$((FAIL + 1))
fi

ssm_associative_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/ssm_associative_scan.ur" 2>&1
)"
if [[ "$ssm_associative_output" == *"Associative SSM output shape: [4, 1]"* ]] && \
    [[ "$ssm_associative_output" == *"Associative SSM final-state shape: [1]"* ]]; then
    echo "PASS cli_ssm_associative_scan"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_ssm_associative_scan"
    echo "$ssm_associative_output"
    FAIL=$((FAIL + 1))
fi

selective_ssm_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/selective_ssm.ur" 2>&1
)"
if [[ "$selective_ssm_output" == *"Selective SSM output shape: [4, 1]"* ]] && \
    [[ "$selective_ssm_output" == *"Selective SSM gate shape: [1, 1]"* ]]; then
    echo "PASS cli_selective_ssm"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_selective_ssm"
    echo "$selective_ssm_output"
    FAIL=$((FAIL + 1))
fi

ssm_linear_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/ssm_linear_scan.ur" 2>&1
)"
if [[ "$ssm_linear_output" == *"Linear SSM output shape: [4, 1]"* ]] && \
    [[ "$ssm_linear_output" == *"Linear SSM transition shape: [2, 2]"* ]]; then
    echo "PASS cli_ssm_linear_scan"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_ssm_linear_scan"
    echo "$ssm_linear_output"
    FAIL=$((FAIL + 1))
fi

neural_ode_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/neural_ode_rk4.ur" 2>&1
)"
if [[ "$neural_ode_output" == *"Neural ODE final-state shape: [2]"* ]] && \
    [[ "$neural_ode_output" == *"Neural ODE field-kernel shape: [2, 2]"* ]]; then
    echo "PASS cli_neural_ode_rk4"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_neural_ode_rk4"
    echo "$neural_ode_output"
    FAIL=$((FAIL + 1))
fi

rope_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/rotary_embedding.ur" 2>&1
)"
if [[ "$rope_output" == *"RoPE query shape: [3, 4]"* ]] && \
    [[ "$rope_output" == *"RoPE key shape: [3, 4]"* ]] && \
    [[ "$rope_output" == *"RoPE attention shape: [3, 4]"* ]]; then
    echo "PASS cli_rotary_embedding"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_rotary_embedding"
    echo "$rope_output"
    FAIL=$((FAIL + 1))
fi

variable_decode_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/transformer_variable_decode.ur" 2>&1
)"
if [[ "$variable_decode_output" == *"Variable decode output shape: [2, 5]"* ]] && \
    [[ "$variable_decode_output" == *"Per-example decode positions: [3, 2]"* ]] && \
    [[ "$variable_decode_output" == *"Per-example KV lengths: [3, 2]"* ]]; then
    echo "PASS cli_transformer_variable_decode"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_transformer_variable_decode"
    echo "$variable_decode_output"
    FAIL=$((FAIL + 1))
fi

greedy_generation_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/transformer_generate_greedy.ur" 2>&1
)"
if [[ "$greedy_generation_output" == *"Greedy generated token IDs:"* ]] && \
    [[ "$greedy_generation_output" == *"Finished by EOS:"* ]] && \
    [[ "$greedy_generation_output" == *"Final decoder positions:"* ]]; then
    echo "PASS cli_transformer_generate_greedy"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_transformer_generate_greedy"
    echo "$greedy_generation_output"
    FAIL=$((FAIL + 1))
fi

sampling_generation_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/transformer_generate_sampling.ur" 2>&1
)"
if [[ "$sampling_generation_output" == *"Sampled token IDs:"* ]] && \
    [[ "$sampling_generation_output" == *"Finished by EOS:"* ]]; then
    echo "PASS cli_transformer_generate_sampling"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_transformer_generate_sampling"
    echo "$sampling_generation_output"
    FAIL=$((FAIL + 1))
fi

beam_generation_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/transformer_generate_beam.ur" 2>&1
)"
if [[ "$beam_generation_output" == *"Beam token IDs:"* ]] && \
    [[ "$beam_generation_output" == *"Finished by EOS:"* ]] && \
    [[ "$beam_generation_output" == *"Beam candidates:"* ]]; then
    echo "PASS cli_transformer_generate_beam"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_transformer_generate_beam"
    echo "$beam_generation_output"
    FAIL=$((FAIL + 1))
fi

encoder_decoder_variable_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/encoder_decoder_variable_decode.ur" 2>&1
)"
if [[ "$encoder_decoder_variable_output" == *"Encoder-decoder output shape: [2, 5]"* ]] && \
    [[ "$encoder_decoder_variable_output" == *"Per-example positions: [3, 2]"* ]] && \
    [[ "$encoder_decoder_variable_output" == *"Self-attention KV lengths: [3, 2]"* ]]; then
    echo "PASS cli_encoder_decoder_variable_decode"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_encoder_decoder_variable_decode"
    echo "$encoder_decoder_variable_output"
    FAIL=$((FAIL + 1))
fi

llm_primitives_tmpdir="$(mktemp -d "${TMPDIR:-/tmp}/uray-llm-primitives.XXXXXX")"
llm_primitives_output="$(
    cd "$llm_primitives_tmpdir" &&
        "$URAY_DIR/uray" \
            "$URAY_DIR/examples/llm_training_primitives.ur" 2>&1
)"
llm_primitives_status=$?
rm -rf "$llm_primitives_tmpdir"
if [[ $llm_primitives_status -eq 0 ]] && \
    [[ "$llm_primitives_output" == *"BPE IDs:"* ]] && \
    [[ "$llm_primitives_output" == *"Decoded: <bos> language models learn <eos>"* ]] && \
    [[ "$llm_primitives_output" == *"Adam step after restore: 1"* ]]; then
    echo "PASS cli_llm_training_primitives"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_llm_training_primitives"
    echo "$llm_primitives_output"
    FAIL=$((FAIL + 1))
fi

gpt_pipeline_tmpdir="$(mktemp -d "${TMPDIR:-/tmp}/uray-gpt-pipeline.XXXXXX")"
cp "$URAY_DIR/examples/gpt_training_pipeline.ur" "$gpt_pipeline_tmpdir/"
cp "$URAY_DIR/examples/tiny_gpt_corpus.txt" "$gpt_pipeline_tmpdir/"
gpt_pipeline_output="$(
    cd "$gpt_pipeline_tmpdir" &&
        "$URAY_DIR/uray" "$gpt_pipeline_tmpdir/gpt_training_pipeline.ur" 2>&1
)"
gpt_pipeline_status=$?
rm -rf "$gpt_pipeline_tmpdir"
if [[ $gpt_pipeline_status -eq 0 ]] && \
    [[ "$gpt_pipeline_output" == *"Validation loss:"* ]] && \
    [[ "$gpt_pipeline_output" == *"Best checkpoint optimizer: adamw"* ]] && \
    [[ "$gpt_pipeline_output" == *"Generated token IDs:"* ]]; then
    echo "PASS cli_gpt_training_pipeline"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_gpt_training_pipeline"
    echo "$gpt_pipeline_output"
    FAIL=$((FAIL + 1))
fi

gpt_streaming_tmpdir="$(mktemp -d "${TMPDIR:-/tmp}/uray-gpt-streaming.XXXXXX")"
cp "$URAY_DIR/examples/gpt_streaming_training.ur" "$gpt_streaming_tmpdir/"
cp "$URAY_DIR/examples/tiny_gpt_corpus.txt" "$gpt_streaming_tmpdir/"
gpt_streaming_output="$(
    cd "$gpt_streaming_tmpdir" &&
        "$URAY_DIR/uray" "$gpt_streaming_tmpdir/gpt_streaming_training.ur" 2>&1
)"
gpt_streaming_status=$?
rm -rf "$gpt_streaming_tmpdir"
if [[ $gpt_streaming_status -eq 0 ]] && \
    [[ "$gpt_streaming_output" == *"Streaming validation loss:"* ]] && \
    [[ "$gpt_streaming_output" == *"Streaming optimizer step:"* ]]; then
    echo "PASS cli_gpt_streaming_training"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_gpt_streaming_training"
    echo "$gpt_streaming_output"
    FAIL=$((FAIL + 1))
fi

rbm_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/rbm_meanfield.ur" 2>&1
)"
if [[ "$rbm_output" == *"RBM weights:"* ]] && \
    [[ "$rbm_output" == *"RBM reconstruction probabilities:"* ]]; then
    echo "PASS cli_rbm_meanfield"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_rbm_meanfield"
    echo "$rbm_output"
    FAIL=$((FAIL + 1))
fi

rbm_train_output="$(
    "$URAY_DIR/uray" "$URAY_DIR/examples/rbm_train.ur" 2>&1
)"
if [[ "$rbm_train_output" == *"RBM learned weights:"* ]] && \
    [[ "$rbm_train_output" == *"RBM sampled reconstruction:"* ]]; then
    echo "PASS cli_rbm_train"
    PASS=$((PASS + 1))
else
    echo "FAIL cli_rbm_train"
    echo "$rbm_train_output"
    FAIL=$((FAIL + 1))
fi

numpy_output="$(
    "$URAY_DIR/uray" --backend=numpy "$TESTS_DIR/numpy_backend.ur" 2>&1
)"
numpy_status=$?
if [ "$numpy_status" -eq 0 ]; then
    check_cli "cli_numpy_backend" "${numpy_output//$'\r'/}" \
        "$(cat "$TESTS_DIR/numpy_backend.expected")"
elif [[ "$numpy_output" == *"Backend numpy требует NumPy"* ]]; then
    echo "SKIP cli_numpy_backend (NumPy не установлен)"
else
    echo "FAIL cli_numpy_backend"
    echo "$numpy_output"
    FAIL=$((FAIL + 1))
fi

echo ""
echo "PASS: $PASS, FAIL: $FAIL"
[ "$FAIL" -eq 0 ]
