# C++ Applications

This directory contains the TensorRT Edge-LLM C++ applications. Every
application includes Edge-LLM headers through `tensorrt_edgellm/` and links to
the exported `TensorRTEdgeLLM` CMake targets.

The applications are built with the main project and installed under `bin`.
They can also be compiled against an installed SDK:

```bash
cmake -S examples/cpp -B build/cpp-examples \
    -DCMAKE_PREFIX_PATH=/path/to/tensorrt-edge-llm \
    -DTRT_PACKAGE_DIR=/path/to/TensorRT
cmake --build build/cpp-examples --parallel
```

The builder applications are `llm_build`, `visual_build`, `audio_build`, and
`action_build`. Runtime applications are `llm_inference`, `llm_stream`,
`llm_bench`, `action_inference`, `qwen3_tts_inference`, and
`multistage_inference`.

`multistage_inference --config <dir>` runs the stage graph that
`tensorrt-edgellm-build` writes into an engine directory as
`multistage_config.json`. For Qwen3-Omni and Qwen3-TTS, it runs the same
engines as `llm_inference --enable-audio-output` and `qwen3_tts_inference` and
reads their request files; for example,
`multistage_inference --config <dir> --prompt "Hello" --out-audio hello.wav`
saves the speech to `hello.wav`. See the
[multi-stage graph guide](../../docs/source/developer_guide/software-design/multi-stage-graph.md)
for its usage and how it differs from those binaries.

## Alpamayo2 offline example

On Linux, build `alpaway_real_2b` with OpenCV and `BUILD_ALPAWAY_REAL=ON`.
It expects an Alpamayo2 FP16 engine root containing `llm`, `visual`, and
tree-action `action` directories, and a directory of videos named
`<clip-id>.camera_<role>_<fov>.mp4`.

```bash
cmake -S . -B build-orin -DTRT_PACKAGE_DIR=/usr -DBUILD_ALPAWAY_REAL=ON
cmake --build build-orin --target alpaway_real_2b --parallel 2
export EDGELLM_PLUGIN_PATH="$PWD/build-orin/lib/libNvInfer_edgellm_plugin.so"
./build-orin/bin/alpaway_real_2b /path/to/engines datasets/data <clip-id> 2.0
```

The optional final argument is the sample time in seconds, at least 2.0.
The example samples 22 frames from six cameras using video frame rates as an
approximation of synchronized timestamps. It simulates a straight-line ego
history and outputs six candidates of 64 raw action pairs, not future poses.
Noise is generated with C++'s random generator, not the PyTorch generator.
The `text` field contains generated reasoning before any meta-action or
trajectory marker. `meta_action`, `raw_text`, and `output_token_ids` preserve
the other generated output.
The model may output a short marker instead of a natural-language explanation.
Use `--seed N` to change the text sampling seed. All six action candidates
currently share that text.

The example uses the same Sensors file-camera factory as the 10B example.
It samples offline sources by video timestamp rather than using the live
four-camera capture loop. To provide file sources explicitly, use
`--camera-config /path/to/cameras.json` with `stream_cameras` entries in
`cross_left`, `front_wide`, `cross_right`, `rear_left`, `rear_right`,
`front_tele` order, each with `role`, `type: "file"`, and `source` fields.
Use `--max-windows N --step-seconds 0.5` to process multiple windows;
`--max-windows 0` continues until the shortest video ends. The default is one
window. With `--show`, press a key to advance or Q/Escape to stop. When saving
multiple dashboards, numbered suffixes are added to the output filename.

To display a dashboard with the front-wide frame, model text, action plots, and
a schematic bird's-eye path for candidate 0, provide the matching checkpoint
config and `--show`. On a headless machine, save the dashboard instead:

```bash
./build-orin/bin/alpaway_real_2b /path/to/engines datasets/data <clip-id> 2.0 \
    --checkpoint-config /path/to/checkpoint/config.json --save-dashboard dashboard.png
```

The preview denormalizes the action using that config and assumes the simulated
5 m/s ego speed. Its integration is approximate, not the provider's pose decoder.
To project it onto the frame, also supply `--preview-calibration
/path/to/front-wide-calibration.json` with calibration matching the video. The
[calibration format](../../docs/source/user_guide/examples/vla/alpamayo.md)
is the same as the 10B example. Without calibration, the path appears only in
the bird's-eye panel.

This is an experimental inference example, not a vehicle controller or a
safety-validated system. Do not send its output to actuators.
