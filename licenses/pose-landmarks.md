# Pose landmark model

[pose_landmarks_tail194_v1.onnx](../models/pose_landmarks_tail194_v1.onnx) is a modified version of Google's MediaPipe Pose Landmarker Full model (Google LLC), distributed under the [Apache License 2.0](Apache-2.0.txt).

The source network is `pose_landmarks_detector.tflite` from the [Google float16 pose landmarker full bundle](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task). The LiteRT listing provides the [model license](https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full) and [bundle digest](https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full/blob/main/pose_landmarker_full.task).

Meme Booth converted the landmark network to ONNX, omitted the segmentation mask, flattened the remaining outputs, and applied AMD Quark A16W8 AdaRound with 250 iterations, keeping the tail from node 194 in FP32. The booth validates this model locally on AMD Windows before enabling it.

| File | SHA-256 |
| --- | --- |
| Original pose_landmarker_full.task | `4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad` |
| Modified pose_landmarks_tail194_v1.onnx | `74db55cb6a8b6fbb92b724f65f0d661586b4af901b12933d96af89158a664b11` |
