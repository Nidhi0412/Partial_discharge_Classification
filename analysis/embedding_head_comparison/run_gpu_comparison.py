import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorflow as tf
import tf2onnx
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
import compare_embedding_heads as comparison

active = None


def accelerated_embeddings(encoder, rows, config):
    global active
    dataset, ordered = comparison.make_dataset(rows, config)
    if active is None or active[0] is not encoder:
        active = None
        signature = [tf.TensorSpec([None, 224, 224, 3], tf.float32, name="scalograms")]

        @tf.function(input_signature=signature, autograph=False)
        def forward(images):
            return encoder(images, training=False)

        print("Converting the frozen feature extractor to ONNX", flush=True)
        model, _ = tf2onnx.convert.from_function(forward, input_signature=signature, opset=17)
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(model.SerializeToString(), sess_options=options,
                                       providers=["DmlExecutionProvider", "CPUExecutionProvider"])
        if session.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError(f"GPU provider unavailable: {session.get_providers()}")
        active = encoder, session
    session = active[1]
    features = []
    start = time.monotonic()
    for index, (images, _) in enumerate(dataset):
        pooled = session.run(None, {session.get_inputs()[0].name: images.numpy()})[0]
        if index == 0:
            reference = encoder(images, training=False).numpy()
            np.testing.assert_allclose(pooled, reference, atol=1e-4, rtol=1e-3)
            print(f"GPU outputs match TensorFlow reference for first batch of {len(ordered)} images",
                  flush=True)
        features.append(pooled)
        if (index + 1) % 20 == 0:
            print(f"Embedded {sum(len(batch) for batch in features)}/{len(ordered)} images "
                  f"in {time.monotonic() - start:.0f} seconds", flush=True)
    features = np.concatenate(features)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite embeddings")
    return normalize(features).astype("float64"), ordered


def record_runtime(name, destination, *args):
    global active
    result = run_backbone(name, destination, *args)
    active = None
    provenance = dict(
        backend="ONNX Runtime DirectML", onnxruntime=ort.__version__,
        tf2onnx=tf2onnx.__version__,
        parity="First batch compared to native TensorFlow in each partition; atol=1e-4, rtol=1e-3",
    )
    comparison.save_json(destination / "embedding_runtime.json", provenance)
    return result


run_backbone = comparison.run_backbone
comparison.normalized_embeddings = accelerated_embeddings
comparison.run_backbone = record_runtime
comparison.main()
