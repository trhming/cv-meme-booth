# Hand landmark model

[hand_landmarks_tuned_v1.onnx](../models/hand_landmarks_tuned_v1.onnx) is a modified version of Google's MediaPipe Hand Landmarker model (Google LLC), distributed under the [Apache License 2.0](Apache-2.0.txt).

The source network is `hand_landmarks_detector.tflite` from the [Google float16 hand landmarker bundle](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task). The [LiteRT model listing](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/blob/main/hand_landmarker.task) identifies the license and bundle digest.

Meme Booth converted the network to ONNX with a flattened output, quantized it with AMD Quark A16W8 AdaRound (250 iterations) and fine-tuned the hand presence and handedness outputs. This experimental version requires local validation on Windows with AMD Vitis AI.

| File | SHA-256 |
| --- | --- |
| Original hand_landmarker.task | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |
| Modified hand_landmarks_tuned_v1.onnx | `35c0bb9d9ca0bfdf50aa30994344552cb54b9f556d629e63bc1035816597aa29` |
