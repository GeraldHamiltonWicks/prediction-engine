import tf from '@tensorflow/tfjs-node';
import { buildEncoder, buildTargetEncoder } from './normalize-data.js';

// ============================================
// 1. PREPARAÇÃO DOS DADOS DE TREINAMENTO
// ============================================

/**
 * Prepares the input features and expected labels
 * as TensorFlow.js tensors.
 *
 * @returns {{ inputXs: tf.Tensor2D, outputYs: tf.Tensor2D }}
 */
export function prepareTrainingData(data, dataConfig) {
    const { target } = dataConfig;

    // Separate input features from expected outputs.
    const features = data.map(({ [target]: _, ...item }) => item);

    // Encode input features.
    const featureEncoder = buildEncoder(features);
    const normalizedData = featureEncoder.encodeAll(features);

    // Encode expected outputs.
    const targetEncoder = buildTargetEncoder(data, target);
    const encodedLabels = targetEncoder.encodeAll(data);

    const inputXs = tf.tensor2d(normalizedData);
    const outputYs = tf.tensor2d(encodedLabels);

    return { inputXs, outputYs, featureEncoder, targetEncoder };
}