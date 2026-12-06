import tf from '@tensorflow/tfjs-node';

const AGE_RANGE = {
    min: 25,
    max: 40
};

// ============================================
// 6. NORMALIZAÇÃO DOS DADOS
// ============================================

/**
 * Normalizes a person's age using the same range
 * applied during the training data preparation.
 *
 * @param {number} age
 * @returns {number}
 */
function normalizeAge(age) {
    return (age - AGE_RANGE.min) /
        (AGE_RANGE.max - AGE_RANGE.min);
}

// ============================================
// 7. PREPARAÇÃO DOS DADOS PARA PREVISÃO
// ============================================

/**
 * Converts a person's information into the input
 * feature format expected by the neural network.
 *
 * @param {{ age: number, color: string, location: string }} person
 * @returns {tf.Tensor2D}
 */
function preparePredictionData(person) {
    const normalizedAge = normalizeAge(person.age);

    const colorEncoding = {
        blue: 0,
        red: 0,
        green: 0
    };

    const locationEncoding = {
        saoPaulo: 0,
        rio: 0,
        curitiba: 0
    };

    colorEncoding[person.color] = 1;
    locationEncoding[person.location] = 1;

    const input = [
        normalizedAge,
        colorEncoding.blue,
        colorEncoding.red,
        colorEncoding.green,
        locationEncoding.saoPaulo,
        locationEncoding.rio,
        locationEncoding.curitiba
    ];

    return tf.tensor2d([input]);
}

// ============================================
// 8. REALIZAÇÃO DAS PREVISÕES
// ============================================

/**
 * Uses the trained model to predict the probabilities
 * for each output category.
 *
 * @param {tf.Sequential} model
 * @param {{ age: number, color: string, location: string }} person
 * @returns {Promise<Array<{ prob: number, index: number }>>}
 */
export async function runPrediction(model, person) {
    const inputTensor = preparePredictionData(person);
    const predictionTensor = model.predict(inputTensor);

    try {
        const predictions = await predictionTensor.array();

        return predictions[0].map((prob, index) => ({
            prob,
            index
        }));
    } finally {
        inputTensor.dispose();
        predictionTensor.dispose();
    }
}