import tf from '@tensorflow/tfjs-node';

// ============================================
// 8. REALIZAÇÃO DAS PREVISÕES
// ============================================

/**
 * Uses the trained model to predict the probabilities for each label.
 *
 * The record is encoded with the same encoder learned from the training
 * data (same normalization ranges and categories), so no feature is
 * hardcoded here.
 *
 * @param {tf.Sequential} model
 * @param {Object} record  Same fields as the training features.
 * @param {{
 *   featureEncoder: { encode: (record: Object) => number[] },
 *   targetEncoder: { labels: string[] }
 * }} encoders
 * @returns {Promise<Array<{ prob: number, index: number, label: string }>>}
 */
export async function runPrediction(model, record, { featureEncoder, targetEncoder }) {
    const inputTensor = tf.tensor2d([featureEncoder.encode(record)]);
    let predictionTensor;

    try {
        predictionTensor = model.predict(inputTensor);
        const predictions = await predictionTensor.array();

        return predictions[0].map((prob, index) => ({
            prob,
            index,
            label: targetEncoder.labels[index]
        }));
    } finally {
        inputTensor.dispose();
        predictionTensor?.dispose();
    }
}