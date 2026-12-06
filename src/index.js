import { pathToFileURL } from 'node:url';
import { prepareTrainingData } from './data/prepare-data.js';
import { trainModel } from './model/train-model.js';
import { runPrediction } from './prediction/predict.js';
import { resolveConfig } from './config/default-config.js';

/**
 * Trains a classifier on any array of JSON records and returns a predictor.
 *
 * @param {{ data: Array<Object>, config: object }} options
 *   config.dataConfig.target is required; see config/default-config.js
 *   for every option and its default.
 * @returns {Promise<{
 *   predict: (record: Object) => Promise<Array<{ prob: number, index: number, label: string }>>,
 *   dispose: () => void
 * }>}
 */
export async function createPredictor({ data, config: userConfig }) {
    const config = resolveConfig(userConfig);

    const { inputXs, outputYs, featureEncoder, targetEncoder } =
        prepareTrainingData(data, config.dataConfig);

    if (config.showLogs) {
        console.log('Features:', featureEncoder.featureNames);
        console.log('Labels:', targetEncoder.labels);
        inputXs.print();
        outputYs.print();
    }

    let trainedModel;

    try {
        trainedModel = await trainModel(inputXs, outputYs, config);
        if (config.showLogs) console.log('\nModel training completed!');
    } finally {
        // Release training tensors after trainModel finishes (or fails).
        inputXs.dispose();
        outputYs.dispose();
    }

    return {
        predict: (record) => runPrediction(trainedModel, record, { featureEncoder, targetEncoder }),
        dispose: () => trainedModel.dispose()
    };
}


// ============================================================
// EVERYTHING BELOW IS ONLY A MANUAL TEST, NOT PART OF THE PACKAGE
// ============================================================

const config = {
    showLogs: true,
    dataConfig: {
        target: 'customerType'
    }
};

const pessoas = [
    { id: "Erick", idade: 30, cor: "azul", localizacao: "são paulo", customerType: 'premium' },
    { id: "Ana", idade: 25, cor: "vermelho", localizacao: "rio de janeiro", customerType: 'medium' },
    { id: "Carlos", idade: 40, cor: "verde", localizacao: "curitiba", customerType: 'basic' }
];

// New person: Zé (same fields as the training features)
const person = {
    idade: 28,
    cor: 'verde',
    localizacao: 'curitiba'
};

async function main() {
    const predictor = await createPredictor({ data: pessoas, config });

    const predictions = await predictor.predict(person);

    console.log('\nPrediction results:');
    console.log(formatPredictions(predictions));

    predictor.dispose();
}

function formatPredictions(predictions) {
    return [...predictions]
        .sort((a, b) => b.prob - a.prob)
        .map(({ label, prob }) => `${label}: ${(prob * 100).toFixed(2)}%`)
        .join('\n');
}

// Only runs when executed directly (`npm start`), not when imported.
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    main().catch(console.error);
}