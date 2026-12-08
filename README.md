# prediction-engine

A small, dataset-agnostic classifier built on [TensorFlow.js](https://www.tensorflow.org/js) (`@tensorflow/tfjs-node`).

Give it an array of JSON records and the name of the column you want to predict. It encodes the data, builds and trains a neural network, and returns a predictor that gives you a probability for every label.

Nothing is tied to a specific dataset: the network's input and output sizes are derived from your data, and everything else (layers, optimizer, loss, epochs, callbacks...) is configurable.

## Requirements

- Node.js 18 or newer
- npm

## Installation

```bash
npm install prediction-engine
```

Things to know before installing:

- The package is **ES modules only**. Your project needs `"type": "module"` in its `package.json` (or use `.mjs` files).
- It depends on `@tensorflow/tfjs-node`, which downloads a native binary during install, so the first install can take a little while.

Using CommonJS? Load it with a dynamic import instead of `require`:

```js
const { createPredictor } = await import('prediction-engine');
```

## Usage guide

Using the package takes four steps: prepare your records, train, predict, and clean up.

### 1. Prepare your data

Training data is an array of plain objects. Each object holds the feature columns plus the column you want to predict (the **target**):

```js
const people = [
    { id: 'Erick',  idade: 30, cor: 'azul',     localizacao: 'são paulo',      customerType: 'premium' },
    { id: 'Ana',    idade: 25, cor: 'vermelho', localizacao: 'rio de janeiro', customerType: 'medium' },
    { id: 'Carlos', idade: 40, cor: 'verde',    localizacao: 'curitiba',       customerType: 'basic' }
];
```

- **Numbers** are scaled to `[0, 1]`. **Strings and booleans** become one column per distinct value.
- A column named `id` is ignored by default. Use `dataConfig.ignore` to ignore others.
- A number that is really a code (a zip code, a zone id) should be listed in `dataConfig.categorical`.
- Every record should have the same fields. Column types are detected from the first record.

### 2. Train a predictor

```js
import { createPredictor } from 'prediction-engine';

const predictor = await createPredictor({
    data: people,
    config: { dataConfig: { target: 'customerType' } }
});
```

`dataConfig.target` is the only required setting. Training runs inside this call, so `await` it. Set `showLogs: false` to keep the console quiet.

### 3. Predict

Pass a record with the same fields as the training features, without the target and without ignored columns:

```js
const predictions = await predictor.predict({
    idade: 28,
    cor: 'verde',
    localizacao: 'curitiba'
});

console.log(predictions);
// [
//   { prob: 0.1442, index: 0, label: 'premium' },
//   { prob: 0.1054, index: 1, label: 'medium' },
//   { prob: 0.7503, index: 2, label: 'basic' }
// ]   (values vary between runs)
```

You get one entry per label, in training order and not sorted. To get the most likely label:

```js
const [best] = [...predictions].sort((a, b) => b.prob - a.prob);

console.log(best.label); // 'basic'
```

### 4. Clean up

```js
predictor.dispose();
```

The model lives in native memory that JavaScript's garbage collector does not free. Call `dispose()` when you are done, especially if your app creates predictors repeatedly.

### Putting it together

```js
import { createPredictor } from 'prediction-engine';

const predictor = await createPredictor({
    data: people,
    config: { showLogs: false, dataConfig: { target: 'customerType' } }
});

try {
    const predictions = await predictor.predict({ idade: 28, cor: 'verde', localizacao: 'curitiba' });
    const [best] = [...predictions].sort((a, b) => b.prob - a.prob);

    console.log(`${best.label} (${(best.prob * 100).toFixed(1)}%)`);
} finally {
    predictor.dispose();
}
```

### Common recipes

**Track training progress** (a progress bar, a loss chart...) with `onEpochEnd`:

```js
const predictor = await createPredictor({
    data,
    config: {
        showLogs: false,
        dataConfig: { target: 'tier' },
        trainingConfig: {
            fit: {
                epochs: 50,
                callbacks: {
                    onEpochEnd: (epoch, logs) => console.log(epoch + 1, logs.loss)
                }
            }
        }
    }
});
```

**Use a bigger network** by listing more hidden layers:

```js
modelConfig: {
    hiddenLayers: [
        { units: 64, activation: 'relu' },
        { units: 32, activation: 'relu' }
    ]
}
```

**Turn tabular data into labels you can rank.** Because `predict` returns a probability for every label, you can use it for ranking and recommendations: filter out what you don't want and sort by `prob`.

### Troubleshooting

- **`config.dataConfig.target is required`**: pass `config: { dataConfig: { target: 'yourColumn' } }`.
- **`Cannot use import statement outside a module` or `require is not defined`**: your project is not using ES modules. Add `"type": "module"` to your `package.json`, or see the CommonJS note under [Installation](#installation).
- **Probabilities are `NaN`**: the record passed to `predict` is missing a numeric feature, or a column you meant to ignore was not listed in `dataConfig.ignore`. Check `showLogs: true` to see the feature names the model expects.
- **Install fails while downloading the TensorFlow binary**: the failure comes from `@tensorflow/tfjs-node`. Check your network and Node version, then reinstall.
- **Memory grows over time**: call `predictor.dispose()` on predictors you no longer use.

## API

### `createPredictor({ data, config })`

Trains a model and returns `Promise<{ predict, dispose }>`.

| Parameter | Description |
| --- | --- |
| `data` | Array of training records. Each record holds the feature columns plus the target column. |
| `config` | Settings, deep-merged over the defaults (see [Configuration](#configuration)). |

### `predictor.predict(record)`

Classifies one record and resolves to an array with one entry per label:

| Field | Description |
| --- | --- |
| `prob` | Probability between 0 and 1. All entries sum to 1. |
| `index` | Position of the label (order of first appearance in the training data). |
| `label` | Value of the target column, e.g. `'premium'`. |

Results are returned in label order, not sorted by probability. Sort them yourself if you want the most likely label first:

```js
const [best] = [...predictions].sort((a, b) => b.prob - a.prob);
```

The record needs the same fields as the training features (no target, no ignored columns).

### `predictor.dispose()`

Frees the model's memory. Call it when you are done predicting.

## Configuration

Your config is deep-merged over the defaults in [`src/config/default-config.js`](src/config/default-config.js), which is the reference for every option. Plain objects are merged key by key, arrays and class instances replace the default, and `null` / `undefined` keep the default.

| Option | Default | Description |
| --- | --- | --- |
| `showLogs` | `true` | Logs the encoded features, labels and training tensors. |
| `dataConfig.target` | none (required) | Column to predict. |
| `dataConfig.ignore` | `['id']` | Columns that are not features. |
| `dataConfig.numeric` | `[]` | Columns forced to be treated as numbers. |
| `dataConfig.categorical` | `[]` | Columns forced to be treated as categories (e.g. numeric codes). |
| `modelConfig.hiddenLayers` | `[{ units: 80, activation: 'relu' }]` | Hidden layers in order. Each object is passed to `tf.layers.dense`. |
| `modelConfig.outputLayer` | `{ activation: 'softmax' }` | Extra options for the output layer. Its `units` come from the number of labels. |
| `trainingConfig.compile.optimizer` | `'adam'` | Optimizer name or a `tf.Optimizer` instance. |
| `trainingConfig.compile.loss` | `'categoricalCrossentropy'` | Loss function. |
| `trainingConfig.compile.metrics` | `['accuracy']` | Metrics reported during training. |
| `trainingConfig.fit` | `{ epochs: 100, shuffle: true, verbose: 0 }` | Passed to `model.fit()`. Accepts any option, such as `batchSize` or `validationSplit`. |
| `trainingConfig.fit.callbacks` | logs loss and accuracy each epoch | TensorFlow.js callbacks. `onEpochEnd(epoch, logs)` is the default logger. |

### Example: another dataset with a custom network

```js
const predictor = await createPredictor({
    data: products,
    config: {
        showLogs: false,
        dataConfig: {
            target: 'tier',
            ignore: ['sku'],
            categorical: ['zone'] // a number, but a code rather than a quantity
        },
        modelConfig: {
            hiddenLayers: [
                { units: 16, activation: 'relu' },
                { units: 8, activation: 'relu' }
            ]
        },
        trainingConfig: {
            compile: { optimizer: 'sgd' },
            fit: {
                epochs: 50,
                batchSize: 2,
                callbacks: {
                    onEpochEnd: (epoch, logs) => console.log(epoch, logs.loss)
                }
            }
        }
    }
});
```

## How it works

1. **Feature encoding** ([`normalize-data.js`](src/data/normalize-data.js)). Column types are detected from the first record. Numbers are min-max normalized to `[0, 1]`, and strings and booleans are one-hot encoded, one column per distinct value.
2. **Target encoding.** The target column is one-hot encoded. The labels are the distinct values in order of first appearance.
3. **Model** ([`create-model.js`](src/model/create-model.js)). A sequential network of dense layers. The input size is the number of encoded feature columns and the output size is the number of labels.
4. **Training** ([`train-model.js`](src/model/train-model.js)). Compiles and fits the model with the options from `trainingConfig`.
5. **Prediction** ([`predict.js`](src/prediction/predict.js)). New records go through the same encoder learned during training, so they are scaled and encoded exactly like the training data.

## Things to know

- **Classification only.** The defaults (softmax output, categorical cross-entropy loss) and the one-hot target encoding assume a classification problem.
- **Unknown categories.** A category that was not in the training data is encoded as all zeros instead of throwing an error.
- **Numeric ranges.** Numbers are scaled with the min and max seen in training. Values outside that range produce values outside `[0, 1]`.
- **Missing features.** If a record passed to `predict` lacks a feature column, its numeric values become `NaN` and so will the predictions. Make sure the record has every feature.
- **Detection uses the first record.** A column's type comes from its value in the first record. Use `dataConfig.numeric` or `dataConfig.categorical` if the first record is not representative.

## Project structure

```
src/
├── index.js                     createPredictor (public entry point)
├── config/
│   └── default-config.js        defaults and config merging
├── data/
│   ├── normalize-data.js        feature and target encoders
│   └── prepare-data.js          encodes records into tensors
├── model/
│   ├── create-model.js          builds the network
│   └── train-model.js           compiles and trains it
└── prediction/
    └── predict.js               encodes a record and runs the model
```

## Development and tests

To work on the package itself, clone the repository, then install and test:

```bash
npm install
npm test
```

Runs every `*.test.js` file with the Node.js test runner. `src/index.test.js` has runnable usage examples for several different datasets.

## License

MIT