/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "Cameras_help.hpp"
#include "common/checkMacros.h"
#include "common/trtUtils.h"
#include "multimodal/common/imageUtils.h"
#include "renders/Render.h"
#include "runtime/llmInferenceRuntime.h"
#include "runtime/llmRuntimeUtils.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace rt = trt_edgellm::rt;
namespace fs = std::filesystem;

namespace
{
struct Camera
{
    char const* suffix;
    char const* role;
    char const* name;
    bool front;
};

std::array<Camera, 6> const kCameras{{{"camera_cross_left_120fov", "cross_left", "Front left camera", false},
    {"camera_front_wide_120fov", "front_wide", "Front camera", true},
    {"camera_cross_right_120fov", "cross_right", "Front right camera", false},
    {"camera_rear_left_70fov", "rear_left", "Rear left camera", false},
    {"camera_rear_right_70fov", "rear_right", "Rear right camera", false},
    {"camera_front_tele_30fov", "front_tele", "Front telephoto camera", true}}};

constexpr double kEGO_SPEED_MPS = 5.0;

struct ActionParameters
{
    double accelMean;
    double accelStd;
    double curvatureMean;
    double curvatureStd;
    double dt;
};

rt::imageUtils::ImageData makeImage(cv::Mat const& frame, bool front)
{
    auto const [height, width]
        = rt::imageUtils::qwenSmartResize(frame.rows, frame.cols, 16, 2, front ? 160 : 80, front ? 192 : 96);
    cv::Mat resized, rgb;
    cv::resize(frame, resized, cv::Size(static_cast<int>(width), static_cast<int>(height)), 0, 0, cv::INTER_CUBIC);
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    rt::Tensor tensor({1, height, width, 3}, rt::DeviceType::kCPU, trt_edgellm::DataType::kUINT8, "offlineFrame");
    std::memcpy(tensor.dataPointer<unsigned char>(), rgb.data, rgb.total() * rgb.elemSize());
    rt::imageUtils::ImageData image(std::move(tensor));
    image.doResize = false;
    return image;
}

rt::LLMGenerationRequest makeRequest(cameras::CameraRig& rig, double time, uint64_t seed, cv::Mat& frontFrame)
{
    if (!std::isfinite(time) || time < 2.0)
    {
        throw std::invalid_argument("The sample time must be finite and at least 2 seconds");
    }
    rt::LLMGenerationRequest request;
    request.maxGenerateLength = 256;
    request.temperature = 0.6F;
    request.topP = 0.98F;
    request.topK = 0;
    request.samplingSeed = seed;
    request.skipSpecialTokens = false;
    rt::LLMGenerationRequest::Request item;
    rt::Message system;
    system.role = "system";
    system.contents.push_back({"text", "You are a driving assistant that generates safe and accurate actions."});
    rt::Message user;
    user.role = "user";
    std::array<double, 5> const frontOffsets{{-2.0, -1.0, -0.5, -0.1, 0.0}};
    std::array<double, 3> const otherOffsets{{-1.0, -0.1, 0.0}};

    std::vector<std::vector<double>> times;
    for (auto const& camera : kCameras)
    {
        std::vector<double> samples;
        if (camera.front)
        {
            for (double offset : frontOffsets)
            {
                samples.push_back(time + offset);
            }
        }
        else
        {
            for (double offset : otherOffsets)
            {
                samples.push_back(time + offset);
            }
        }
        times.push_back(std::move(samples));
    }
    auto const frames = rig.sampleAt(times);
    double const referenceTime = frames.back().back().sourceSeconds.value();

    for (size_t i = 0; i < kCameras.size(); ++i)
    {
        auto const& camera = kCameras[i];
        user.contents.push_back({"text", std::string(camera.name) + ": "});
        for (size_t j = 0; j < frames[i].size(); ++j)
        {
            auto const& frame = frames[i][j];
            if (i == 1 && j + 1 == frames[i].size())
            {
                frontFrame = frame.image.clone();
            }
            double delta = frame.sourceSeconds.value() - referenceTime;
            if (std::abs(delta) < 0.05)
            {
                delta = 0.0;
            }
            std::ostringstream label;
            label << "<t=" << std::fixed << std::setprecision(1) << delta << "s>";
            user.contents.push_back({"text", label.str()});
            user.contents.push_back({"image", ""});
            item.imageBuffers.push_back(makeImage(frame.image, camera.front));
        }
    }
    if (item.imageBuffers.size() != 22)
    {
        throw std::runtime_error("Expected 22 input images");
    }

    // The identity orientation is fixed; this checkpoint encodes XYZ deltas only.
    auto const ego = nlohmann::json::parse(
        R"({"origin":[0.0,0.0,0.0],"velocity":[5.0,0.0,0.0],"dt":0.1,"rotation":[[1,0,0],[0,1,0],[0,0,1]]})");
    auto const origin = ego.at("origin").get<std::array<float, 3>>();
    auto const velocity = ego.at("velocity").get<std::array<float, 3>>();
    if (velocity[0] != kEGO_SPEED_MPS)
    {
        throw std::runtime_error("Simulated ego history does not match preview speed");
    }
    float const dt = ego.at("dt").get<float>();
    std::array<std::array<float, 3>, 20> poses{};
    for (size_t i = 0; i < poses.size(); ++i)
    {
        for (size_t axis = 0; axis < 3; ++axis)
        {
            poses[i][axis] = origin[axis] + velocity[axis] * dt * static_cast<float>(i);
        }
    }
    item.pastTrajectory.emplace();
    for (size_t i = 1; i < poses.size(); ++i)
    {
        item.pastTrajectory->emplace_back(
            poses[i][0] - poses[0][0], poses[i][1] - poses[0][1], poses[i][2] - poses[0][2]);
    }
    user.contents.push_back({"text", "\n"});
    std::string history = rt::kTrajHistoryStartStr;
    for (int i = 0; i < 57; ++i)
    {
        history += rt::kTrajHistoryPadStr;
    }
    history += rt::kTrajHistoryEndStr;
    user.contents.push_back({"text", std::move(history)});
    user.contents.push_back({"text",
        "\nNavigation input is: Follow the road.\n"
        "Your task: output the chain-of-thought reasoning of the driving process, "
        "then output the future trajectory."});
    item.messages.push_back(std::move(system));
    item.messages.push_back(std::move(user));
    request.requests.push_back(std::move(item));
    return request;
}
} // namespace

int main(int argc, char** argv)
{
    if (argc < 4)
    {
        std::cerr << "Usage: " << argv[0] << " ENGINE_ROOT DATA_DIR CLIP_ID [TIME_SECONDS]"
                  << " [--show] [--save-dashboard PATH] [--checkpoint-config PATH]"
                  << " [--preview-calibration PATH] [--camera-config PATH]"
                  << " [--max-windows N] [--step-seconds SECONDS] [--seed N]\n";
        return 2;
    }
    try
    {
        double time = 2.0;
        int next = 4;
        if (next < argc && std::string(argv[next]).rfind("--", 0) != 0)
        {
            std::string const value(argv[next++]);
            size_t parsed{};
            time = std::stod(value, &parsed);
            if (parsed != value.size())
            {
                throw std::invalid_argument("Sample time must be a number");
            }
        }
        bool show = false;
        size_t maxWindows = 1;
        uint64_t seed = 5;
        double step = 0.5;
        std::string outputImage, checkpointConfig, calibrationFile, cameraConfig;
        while (next < argc)
        {
            std::string const option(argv[next++]);
            if (option == "--show")
            {
                show = true;
            }
            else if (option == "--save-dashboard" || option == "--checkpoint-config"
                || option == "--preview-calibration" || option == "--camera-config" || option == "--max-windows"
                || option == "--step-seconds" || option == "--seed")
            {
                if (next >= argc || std::string(argv[next]).empty() || std::string(argv[next]).rfind("--", 0) == 0)
                {
                    throw std::invalid_argument("Missing value for " + option);
                }
                if (option == "--save-dashboard")
                {
                    outputImage = argv[next++];
                }
                else if (option == "--checkpoint-config")
                {
                    checkpointConfig = argv[next++];
                }
                else if (option == "--preview-calibration")
                {
                    calibrationFile = argv[next++];
                }
                else if (option == "--camera-config")
                {
                    cameraConfig = argv[next++];
                }
                else
                {
                    std::string const value(argv[next++]);
                    size_t parsed{};
                    if (option == "--max-windows" || option == "--seed")
                    {
                        if (value.find_first_not_of("0123456789") != std::string::npos)
                        {
                            throw std::invalid_argument(option + " must be a non-negative integer");
                        }
                        auto const number = std::stoull(value, &parsed);
                        if (option == "--seed")
                        {
                            seed = number;
                        }
                        else
                        {
                            maxWindows = number;
                        }
                    }
                    else
                    {
                        step = std::stod(value, &parsed);
                    }
                    if (parsed != value.size())
                    {
                        throw std::invalid_argument("Invalid value for " + option);
                    }
                }
            }
            else
            {
                throw std::invalid_argument("Unknown option: " + option);
            }
        }
        if (!std::isfinite(time) || time < 2.0 || !std::isfinite(step) || step <= 0 || time + step <= time)
        {
            throw std::invalid_argument(
                "Start time must be at least 2s and the window step must be finite and positive");
        }
        bool const visualize = show || !outputImage.empty();
        if (visualize && checkpointConfig.empty())
        {
            throw std::invalid_argument("Visualization requires --checkpoint-config from the matching 2B checkpoint");
        }
        if (!calibrationFile.empty() && !visualize)
        {
            throw std::invalid_argument("--preview-calibration requires --show or --save-dashboard");
        }
        auto const* display = std::getenv("DISPLAY");
        auto const* wayland = std::getenv("WAYLAND_DISPLAY");
        if (show && (display == nullptr || *display == '\0') && (wayland == nullptr || *wayland == '\0'))
        {
            throw std::runtime_error("--show requires a graphical display; use --save-dashboard on a headless machine");
        }
        std::optional<ActionParameters> actionParameters;
        std::optional<Alpaway::CameraCalibration> calibration;
        if (visualize)
        {
            std::ifstream input(checkpointConfig);
            if (!input)
            {
                throw std::runtime_error("Cannot open checkpoint config: " + checkpointConfig);
            }
            auto const config = nlohmann::json::parse(input).at("expert_config").at("action_space_cfg");
            ActionParameters const params{config.at("accel_mean").get<double>(), config.at("accel_std").get<double>(),
                config.at("curvature_mean").get<double>(), config.at("curvature_std").get<double>(),
                config.at("dt").get<double>()};
            if (!std::isfinite(params.accelMean) || !std::isfinite(params.accelStd) || params.accelStd <= 0
                || !std::isfinite(params.curvatureMean) || !std::isfinite(params.curvatureStd)
                || params.curvatureStd <= 0 || !std::isfinite(params.dt) || params.dt <= 0)
            {
                throw std::invalid_argument("Invalid action normalization or timestep in checkpoint config");
            }
            actionParameters = params;
            if (!calibrationFile.empty())
            {
                calibration = Alpaway::loadCalibration(calibrationFile);
            }
        }
        nlohmann::json cameraSettings;
        std::vector<std::string> roles;
        for (auto const& camera : kCameras)
        {
            roles.emplace_back(camera.role);
            cameraSettings["stream_cameras"].push_back({{"role", camera.role}, {"type", "file"},
                {"source", (fs::path(argv[2]) / (std::string(argv[3]) + "." + camera.suffix + ".mp4")).string()}});
        }
        if (!cameraConfig.empty())
        {
            std::ifstream input(cameraConfig);
            if (!input)
            {
                throw std::runtime_error("Cannot open camera config: " + cameraConfig);
            }
            cameraSettings = nlohmann::json::parse(input);
        }
        cameras::CameraRig rig(cameraSettings, roles, false);
        double const endTime = rig.lastTimestamp();
        if (time > endTime)
        {
            throw std::invalid_argument("Start time exceeds the common video duration");
        }
        auto plugin = trt_edgellm::loadEdgellmPluginLib();
        if (!plugin)
        {
            throw std::runtime_error("Cannot load TensorRT Edge LLM plugin");
        }
        cudaStream_t stream{};
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        struct StreamGuard
        {
            cudaStream_t stream;
            ~StreamGuard()
            {
                cudaStreamDestroy(stream);
            }
        } guard{stream};
        fs::path const root(argv[1]);
        rt::LLMInferenceRuntime runtime(
            (root / "llm").string(), root.string(), std::unordered_map<std::string, std::string>{}, stream);
        runtime.setActionNoiseSeed(5);
        for (size_t window = 0; (maxWindows == 0 || window < maxWindows) && time <= endTime; ++window, time += step)
        {
            cv::Mat frontFrame;
            auto request = makeRequest(rig, time, seed, frontFrame);
            rt::LLMGenerationResponse response;
            if (!runtime.handleRequest(request, response, stream))
            {
                throw std::runtime_error("Alpamayo2 inference failed");
            }
            if (response.outputActionCandidates.size() != 1 || response.outputActionCandidates[0].size() != 6)
            {
                throw std::runtime_error("Expected six action candidates");
            }
            nlohmann::json actions = nlohmann::json::array();
            for (auto const& candidate : response.outputActionCandidates[0])
            {
                if (candidate.size() != 64)
                {
                    throw std::runtime_error("Expected 64 actions per candidate");
                }
                auto points = nlohmann::json::array();
                for (auto const& [first, second] : candidate)
                {
                    if (!std::isfinite(first) || !std::isfinite(second))
                    {
                        throw std::runtime_error("Action candidate contains a non-finite value");
                    }
                    points.push_back({first, second});
                }
                actions.push_back(std::move(points));
            }
            // The final sampled token is not part of the action prefix; future_start is penultimate.
            auto const& ids = response.outputIds.at(0);
            if (ids.size() < 2 || ids[ids.size() - 2] != 135084)
            {
                throw std::runtime_error("Missing future trajectory anchor in CoC output");
            }
            std::string const rawText = response.outputTexts.at(0);
            auto const anchor = rawText.find("<|traj_future_start|>");
            if (anchor == std::string::npos)
            {
                throw std::runtime_error("Cannot locate CoC boundary in decoded text");
            }
            std::string const text = rawText.substr(0, anchor);
            std::smatch metaStart;
            static std::regex const metaPattern(R"((Longitudinal|Lateral|Lane)\s*:)");
            bool const hasMeta = std::regex_search(text, metaStart, metaPattern);
            std::string coc = hasMeta ? text.substr(0, metaStart.position()) : text;
            auto const last = coc.find_last_not_of(" \t\r\n");
            coc = last == std::string::npos ? std::string{} : coc.substr(0, last + 1);
            std::string const metaAction = hasMeta ? text.substr(metaStart.position()) : std::string{};
            nlohmann::json output{{"clip", argv[3]}, {"time_seconds", time},
                {"input_images", request.requests[0].imageBuffers.size()},
                {"input_tokens", response.inputTokenCounts.at(0)}, {"sampling_seed", seed}, {"text", coc},
                {"meta_action", metaAction}, {"raw_text", rawText}, {"output_token_ids", ids},
                {"raw_action_candidates", std::move(actions)}};
            cv::Mat dashboard;
            if (visualize)
            {
                auto const& params = actionParameters.value();
                std::vector<std::pair<float, float>> physicalActions;
                for (auto const& [accel, curvature] : response.outputActionCandidates[0][0])
                {
                    physicalActions.emplace_back(static_cast<float>(accel * params.accelStd + params.accelMean),
                        static_cast<float>(curvature * params.curvatureStd + params.curvatureMean));
                }
                Alpaway::Render renderer;
                dashboard = renderer.dashboard(frontFrame, coc, physicalActions,
                    Alpaway::TrajectoryPreview{kEGO_SPEED_MPS, params.dt}, calibration);
                renderer.drawText(dashboard, {20, 885}, "2B candidate 0 | simulated ego | approximate preview",
                    Alpaway::YELLOW, Alpaway::FONT_HERSHEY_SIMPLEX, 0.55, 1);
                fs::path savedPath(outputImage);
                if (maxWindows != 1)
                {
                    std::ostringstream suffix;
                    suffix << "_" << std::setfill('0') << std::setw(6) << window;
                    savedPath = savedPath.parent_path()
                        / (savedPath.stem().string() + suffix.str() + savedPath.extension().string());
                }
                if (!outputImage.empty() && !cv::imwrite(savedPath.string(), dashboard))
                {
                    throw std::runtime_error("Cannot write dashboard: " + savedPath.string());
                }
            }
            std::cout << "CoC [" << time << "s]: " << coc << '\n' << output.dump(2) << std::endl;
            if (show)
            {
                cv::imshow("Alpamayo2 | front wide", dashboard);
                int const key = cv::waitKey(0);
                if (key == 27 || key == 'q')
                {
                    break;
                }
            }
        }
        if (show)
        {
            cv::destroyAllWindows();
        }
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << "Alpamayo2: " << error.what() << '\n';
        return 1;
    }
}