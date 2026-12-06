/**
 * Default configuration for the prediction engine.
 *
 * Nothing in the pipeline is tied to a specific dataset: every value that
 * used to be hardcoded (layer sizes, activations, optimizer, loss, epochs,
 * which column is the target...) lives here and can be overridden by the
 * `config` object passed to `createPredictor`.
 *
 * Input size (number of features) and output size (number of classes) are
 * NOT configured: they are derived from the encoded data.
 */
export const defaultConfig = {
    showLogs: true,

    dataConfig: {
        // Name of the column to predict. Required.
        target: null,
        // Columns that are not features (identifiers, etc.).
        ignore: ['id'],
        // Force a column type, overriding the automatic detection.
        numeric: [],
        categorical: []
    },

    modelConfig: {
        // Any option accepted by tf.layers.dense can be added to a layer.
        hiddenLayers: [
            { units: 80, activation: 'relu' }
        ],
        // Extra options for the output layer (units are derived from the labels).
        outputLayer: { activation: 'softmax' }
    },

    trainingConfig: {
        // Passed straight to model.compile().
        // `optimizer` may be a name ('adam') or a tf.Optimizer instance.
        compile: {
            optimizer: 'adam',
            loss: 'categoricalCrossentropy',
            metrics: ['accuracy']
        },
        // Passed straight to model.fit() (epochs, batchSize, validationSplit...).
        fit: {
            epochs: 100,
            shuffle: true,
            verbose: 0,
            // Called after every epoch with (epoch, logs). Replace it with your
            // own function (progress bar, metrics collector...). A custom function
            // always runs; the default one only runs when `showLogs` is true.
            callbacks: {
                onEpochEnd: defaultOnEpochEnd
            }
        },
    }
};

/**
 * Default per-epoch logger. Only runs when `showLogs` is true, unless you
 * pass it explicitly as `trainingConfig.onEpochEnd`.
 *
 * @param {number} epoch  Zero-based epoch index.
 * @param {{ loss: number, acc?: number, accuracy?: number }} logs
 */
export function defaultOnEpochEnd(epoch, logs) {
    console.log(
        `Epoch: ${epoch + 1} | ` +
        `Loss: ${logs.loss} | ` +
        `Accuracy: ${logs.acc ?? logs.accuracy ?? 'N/A'}`
    );
}

const isPlainObject = value =>
    value !== null &&
    typeof value === 'object' &&
    Object.getPrototypeOf(value) === Object.prototype;

/**
 * Deep-merges `overrides` on top of `base` without mutating either.
 * Plain objects are merged key by key; arrays, class instances (e.g. a
 * tf.Optimizer) and primitives replace the base value. `null` and
 * `undefined` overrides are ignored, so `trainingConfig: null` keeps defaults.
 */
function mergeDeep(base, overrides) {
    if (!isPlainObject(base) || !isPlainObject(overrides)) {
        return overrides ?? base;
    }

    const result = { ...base };

    for (const [key, value] of Object.entries(overrides)) {
        if (value === null || value === undefined) continue;

        result[key] = key in base ? mergeDeep(base[key], value) : value;
    }

    return result;
}

/**
 * Merges a user config on top of the defaults and validates it.
 *
 * @param {object} [userConfig]
 * @returns {typeof defaultConfig}
 */
export function resolveConfig(userConfig = {}) {
    const config = mergeDeep(defaultConfig, userConfig);

    if (!config.dataConfig.target) {
        throw new Error('config.dataConfig.target is required');
    }

    return config;
}