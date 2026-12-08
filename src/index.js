import { prepareTrainingData } from './data/prepare-data.js';
import { trainModel } from './model/train-model.js';
import { runPrediction } from './prediction/predict.js';
import { resolveConfig } from './config/default-config.js';

/**
 * Trains a classifier on any array of JSON records and returns a predictor.
 *
 * Only `config.dataConfig.target` (the column to predict) is required.
 * Every other option, with its default, is documented in
 * `config/default-config.js`.
 *
 * @param {Object} options
 * @param {Array<Object>} options.data  Training records, target column included.
 * @param {Object} options.config  Settings merged over the defaults.
 * @returns {Promise<{
 *   predict: (record: Object) => Promise<Array<{ prob: number, index: number, label: string }>>,
 *   dispose: () => void
 * }>}
 *   `predict` takes a record with the same fields as the training features
 *   and returns one probability per label. Call `dispose` when you are done.
 *
 * @example
 * const config = { dataConfig: { target: 'customerType' } };
 *
 * const pessoas = [
 *     { id: 'Erick',  idade: 30, cor: 'azul',     localizacao: 'são paulo',      customerType: 'premium' },
 *     { id: 'Ana',    idade: 25, cor: 'vermelho', localizacao: 'rio de janeiro', customerType: 'medium' },
 *     { id: 'Carlos', idade: 40, cor: 'verde',    localizacao: 'curitiba',       customerType: 'basic' }
 * ];
 *
 * const predictor = await createPredictor({ data: pessoas, config });
 *
 * const predictions = await predictor.predict({ idade: 28, cor: 'verde', localizacao: 'curitiba' });
 * console.log(predictions);
 * // [
 * //   { prob: 0.1442, index: 0, label: 'premium' },
 * //   { prob: 0.1054, index: 1, label: 'medium' },
 * //   { prob: 0.7503, index: 2, label: 'basic' }
 * // ]
 *
 * predictor.dispose(); // Releases the resources allocated by the trained model.
 */
export async function createPredictor({ data, config: userConfig }) {
    const config = resolveConfig(userConfig);
    const { inputXs, outputYs, featureEncoder, targetEncoder } = prepareTrainingData(data, config.dataConfig);

    if (config.showLogs) {
        console.log('Features:', featureEncoder.featureNames);
        console.log('Labels:', targetEncoder.labels);
        inputXs.print();
        outputYs.print();
    }

    let trainedModel = null;

    try {
        trainedModel = await trainModel(inputXs, outputYs, config);
        if (config.showLogs) console.log('\nModel training completed!');
        if (!trainedModel) throw new Error('Expect to "trainedModel" to be defined.');
    } 
    catch (error) {
        console.error('Failed to trainMode(). Error: ', error);
    }
    finally {
        // Release training tensors after trainModel finishes (or fails).
        inputXs.dispose();
        outputYs.dispose();
    }

    /**
     * Predicts the class probabilities for a given record.
     *
     * The record must contain the same feature fields used during training,
     * excluding the target column.
     *
     * @param {Object} record - Record containing the features to predict.
     * @returns {Promise<Array<{ prob: number, index: number, label: string }>>}
     *   A list of predictions, each containing the predicted class probability,
     *   its index, and its corresponding label.
     */
    function predict(record) {
        return runPrediction(trainedModel, record, { featureEncoder, targetEncoder });
    }

    /**
     * Releases the resources allocated by the trained model.
     *
     * Call this function when the predictor is no longer needed.
     *
     * @returns {void}
     */
    function dispose() {
        return () => trainedModel.dispose();
    }

    return {
        predict,
        dispose
    };
}