
import tf from '@tensorflow/tfjs-node';

const SHOW_TRAIN_MODEL_LOGS = true;

const TRAINING_CONFIG = {
    epochs: 100,
    shuffle: true,
    verbose: 0
};

const MODEL_CONFIG = {
    inputFeatures: 7,
    hiddenNeurons: 80,
    outputCategories: 3
};

const ACTIVATION_FUNCTIONS = {
    hidden: 'relu',
    output: 'softmax'
};

// Input order:
// [normalized_age, blue, red, green, sao_paulo, rio, curitiba]
const INPUT_FEATURES = {
    age: 0,
    blue: 1,
    red: 2,
    green: 3,
    saoPaulo: 4,
    rio: 5,
    curitiba: 6
};

// Output order:
// [premium, medium, basic]
const LABELS = ['Premium', 'Medium', 'Basic'];

const AGE_RANGE = {
    min: 25,
    max: 40
};

// ============================================
// 1. PREPARAÇÃO DOS DADOS DE TREINAMENTO
// ============================================

/**
 * Prepares the input features and expected labels
 * as TensorFlow.js tensors.
 *
 * @returns {{ inputXs: tf.Tensor2D, outputYs: tf.Tensor2D }}
 */
function prepareTrainingData() {
    // Exemplo de pessoas para treino (cada pessoa com idade, cor e localização)
    // const pessoas = [
    //     { nome: "Erick", idade: 30, cor: "azul", localizacao: "São Paulo" },
    //     { nome: "Ana", idade: 25, cor: "vermelho", localizacao: "Rio" },
    //     { nome: "Carlos", idade: 40, cor: "verde", localizacao: "Curitiba" }
    // ];
    const normalizedPeople = [
        [0.33, 1, 0, 0, 1, 0, 0], // Erick
        [0, 0, 1, 0, 0, 1, 0],    // Ana
        [1, 0, 0, 1, 0, 0, 1]     // Carlos
    ];

    const peopleLabels = [
        [1, 0, 0], // Erick → Premium
        [0, 1, 0], // Ana → Medium
        [0, 0, 1]  // Carlos → Basic
    ];

    const inputXs = tf.tensor2d(normalizedPeople);
    const outputYs = tf.tensor2d(peopleLabels);

    return { inputXs, outputYs };
}

// ============================================
// 2. CRIAÇÃO DA ARQUITETURA DA REDE
// ============================================

/**
 * Creates the hidden layer of the neural network.
 *
 * @returns {tf.layers.Layer}
 */
function createHiddenLayer() {
    return tf.layers.dense({
        inputShape: [MODEL_CONFIG.inputFeatures],
        units: MODEL_CONFIG.hiddenNeurons,
        activation: ACTIVATION_FUNCTIONS.hidden
    });
}

/**
 * Creates the output layer of the neural network.
 *
 * @returns {tf.layers.Layer}
 */
function createOutputLayer() {
    return tf.layers.dense({
        units: MODEL_CONFIG.outputCategories,
        activation: ACTIVATION_FUNCTIONS.output
    });
}

/**
 * Creates the sequential neural network architecture.
 *
 * @returns {tf.Sequential}
 */
function createModelArchitecture() {
    const model = tf.sequential();

    model.add(createHiddenLayer());
    model.add(createOutputLayer());

    return model;
}

// ============================================
// 3. CONFIGURAÇÃO DO TREINAMENTO
// ============================================

/**
 * Returns the optimizer configuration.
 *
 * @returns {tf.Optimizer}
 */
function getOptimizerConfig() {
    return tf.train.adam();
}

/**
 * Returns the loss function configuration.
 *
 * @returns {string}
 */
function getLossConfig() {
    return 'categoricalCrossentropy';
}

/**
 * Compiles the neural network with its optimizer,
 * loss function, and evaluation metrics.
 *
 * @param {tf.Sequential} model
 * @returns {void}
 */
function compileModel(model) {
    model.compile({
        optimizer: getOptimizerConfig(),
        loss: getLossConfig(),
        metrics: ['accuracy']
    });
}

// ============================================
// 4. MONITORAMENTO DO TREINAMENTO
// ============================================

/**
 * Creates callbacks to monitor training progress.
 *
 * @returns {object}
 */
function createTrainingCallbacks() {
    if (!SHOW_TRAIN_MODEL_LOGS) {
        return {};
    }

    return {
        onEpochEnd: (epoch, logs) => {
            console.log(
                `Epoch: ${epoch + 1} | ` +
                `Loss: ${logs.loss} | ` +
                `Accuracy: ${logs.acc ?? logs.accuracy ?? 'N/A'}`
            );
        }
    };
}

// ============================================
// 5. TREINAMENTO DO MODELO
// ============================================

/**
 * Trains the neural network using the provided tensors.
 *
 * @param {tf.Tensor2D} inputXs
 * @param {tf.Tensor2D} outputYs
 * @returns {Promise<tf.Sequential>}
 */
async function trainModel(inputXs, outputYs) {
    const model = createModelArchitecture();

    compileModel(model);

    await model.fit(inputXs, outputYs, {
        ...TRAINING_CONFIG,
        callbacks: createTrainingCallbacks()
    });

    return model;
}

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
async function predictPerson(model, person) {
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

// ============================================
// 9. FORMATAÇÃO DOS RESULTADOS
// ============================================

/**
 * Sorts prediction probabilities and converts their
 * indexes into their corresponding category names.
 *
 * @param {Array<{ prob: number, index: number }>} predictions
 * @returns {string}
 */
function formatPredictions(predictions) {
    return [...predictions]
        .sort((a, b) => b.prob - a.prob)
        .map(prediction => {
            const label = LABELS[prediction.index];
            const probability = (prediction.prob * 100).toFixed(2);

            return `${label}: ${probability}%`;
        })
        .join('\n');
}

// ============================================
// 10. EXECUÇÃO PRINCIPAL
// ============================================

/**
 * Executes the complete training and prediction process.
 *
 * @returns {Promise<void>}
 */
async function main() {
    const { inputXs, outputYs } = prepareTrainingData();

    inputXs.print();
    outputYs.print();

    const trainedModel = await trainModel(inputXs, outputYs);

    console.log('\nModel training completed!');

    // New person: Zé
    const person = {
        age: 28,
        color: 'green',
        location: 'curitiba'
    };

    const predictions = await predictPerson(trainedModel, person);

    console.log('\nPrediction results:');
    console.log(formatPredictions(predictions));

    // Release training tensors
    inputXs.dispose();
    outputYs.dispose();

    // Release trained model
    trainedModel.dispose();
}

main().catch(console.error);
