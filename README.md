# prediction-engine

A small, dataset-agnostic classifier built on [TensorFlow.js](https://www.tensorflow.org/js) (`@tensorflow/tfjs-node`).

Give it an array of JSON records and the name of the column you want to predict. It encodes the data, builds and trains a neural network, and returns a predictor that gives you a probability for every label.

Nothing is tied to a specific dataset: the network's input and output sizes are derived from your data, and everything else (layers, optimizer, loss, epochs, callbacks...) is configurable.

## Requirements

- Node.js 18 or newer
- npm

## Installation

```bash
npm install
```

## Using it as a local package

You can use this project from another project on your machine without publishing it to npm. In the steps below, `prediction-engine/` is this repository and `my-app/` is the project that will use it.

1. **Install this project's dependencies** (once):

   ```bash
   cd prediction-engine
   npm install
   ```

2. **Install it in your other project** by pointing npm at the folder:

   ```bash
   cd ../my-app
   npm install ../prediction-engine
   ```

   npm adds a dependency on the local folder to `my-app/package.json` and links it into `node_modules`. Changes you make in `prediction-engine/` show up in `my-app` right away, with no reinstall.

3. **Make sure `my-app` uses ES modules**, because this package is ESM-only. Add `"type": "module"` to `my-app/package.json`, or name your file `.mjs`.

4. **Import and use it**:

   ```js
   import { createPredictor } from 'prediction-engine';

   const predictor = await createPredictor({
       data: people,
       config: { dataConfig: { target: 'customerType' } }
   });
   ```

### Alternatives

- **`npm link`** keeps one global link, handy when several projects use the package:

  ```bash
  cd prediction-engine && npm link
  cd ../my-app && npm link prediction-engine
  ```

  Running `npm install` in `my-app` later removes the link, so run `npm link prediction-engine` again if that happens.

- **`npm pack`** installs exactly what would be published, so it is a good final check before releasing. Test files are left out of the package.

  ```bash
  cd prediction-engine && npm pack        # creates prediction-engine-1.0.0.tgz
  cd ../my-app && npm install ../prediction-engine/prediction-engine-1.0.0.tgz
  ```

### Troubleshooting

- **`Cannot find package 'prediction-engine'`**: run `npm install` inside `prediction-engine/` first, then repeat step 2.
- **`require is not defined` or `Cannot use import statement`**: `my-app` is not using ES modules (step 3).
- **`@tensorflow/tfjs-node` errors**: it is a dependency of this package and downloads a native binary on install. Reinstall in `prediction-engine/` if the download failed.

## Quick start

```js
import { createPredictor } from './src/index.js';

const people = [
    { id: 'Erick',  idade: 30, cor: 'azul',     localizacao: 'são paulo',      customerType: 'premium' },
    { id: 'Ana',    idade: 25, cor: 'vermelho', localizacao: 'rio de janeiro', customerType: 'medium' },
    { id: 'Carlos', idade: 40, cor: 'verde',    localizacao: 'curitiba',       customerType: 'basic' }
];

const predictor = await createPredictor({
    data: people,
    config: { dataConfig: { target: 'customerType' } }
});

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

predictor.dispose();
```

The only required setting is `dataConfig.target`, the column to predict. If it is missing, `createPredictor` throws.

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

## Tests

```bash
npm test
```

Runs every `*.test.js` file with the Node.js test runner. `src/index.test.js` has runnable usage examples for several different datasets.

## License

MIT