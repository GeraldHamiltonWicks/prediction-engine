import { prepareTrainingData } from './data/prepare-data.js';
import { trainModel } from './model/train-model.js';
import { runPrediction } from './prediction/predict.js';

const config = {
    showLogs: true,
    dataConfig: {
        target: 'customerType'
    },
    trainingConfig: null
};

const pessoas = [
    { id: "Erick", idade: 30, cor: "azul", localizacao: "são paulo", customerType: 'premium' }, 
    { id: "Ana", idade: 25, cor: "vermelho", localizacao: "rio de janeiro", customerType: 'medium' }, 
    { id: "Carlos", idade: 40, cor: "verde", localizacao: "curitiba", customerType: 'basic' } 
];

// New person: Zé
const person = {
    age: 28,
    color: 'green',
    location: 'curitiba'
};

export async function createPredictor({ data, config }) {
    const { inputXs, outputYs } = prepareTrainingData(data, config?.dataConfig);
    const showLogs = config?.showLogs;

    console.log('Input data:', await inputXs.array());
    console.log('Output data:', await outputYs.array());

    if (showLogs) inputXs.print();
    if (showLogs) outputYs.print();

    const trainedModel = await trainModel(inputXs, outputYs, config);
    console.log('\nModel training completed!');

    // Release training tensors after trainModel finishes.
    inputXs.dispose();
    outputYs.dispose();

    return { 
        predict: (elementToPredict) => runPrediction(trainedModel, elementToPredict),
        dispose: () => trainedModel.dispose()
    }
}

// Output order:
// [premium, medium, basic]
const LABELS = ['Premium', 'Medium', 'Basic'];

// ============================================
// 10. EXECUÇÃO PRINCIPAL
// ============================================

/**
 * Executes the complete training and prediction process.
 *
 * @returns {Promise<void>}
 */
async function main() {
    const predictor = await createPredictor({ data: pessoas, config })

    const predictions = await predictor.predict(person);
    
    console.log('\nPrediction results:');
    console.log('[test] predictions: ', predictions);
    console.log(formatPredictions(predictions));

    // Release trained model
    predictor.dispose();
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

// Standard output
// Prediction results:
// Basic: 75.03%
// Premium: 14.42%
// Medium: 10.54%
main().catch(console.error);
