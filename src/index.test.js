
// import test from 'node:test';
// import assert from 'node:assert/strict';

// import { createPredictor } from './index.js';

// const data = [
//     {
//         id: 'Erick',
//         idade: 30,
//         cor: 'azul',
//         localizacao: 'são paulo',
//         customerType: 'premium'
//     },
//     {
//         id: 'Ana',
//         idade: 25,
//         cor: 'vermelho',
//         localizacao: 'rio de janeiro',
//         customerType: 'medium'
//     },
//     {
//         id: 'Carlos',
//         idade: 40,
//         cor: 'verde',
//         localizacao: 'curitiba',
//         customerType: 'basic'
//     }
// ];

// const config = {
//     showLogs: false,
//     dataConfig: {
//         target: 'customerType'
//     },
//     trainingConfig: null
// };

// const person = {
//     idade: 28,
//     cor: 'verde',
//     localizacao: 'curitiba'
// };

// test('createPredictor', async (t) => {
//     await t.test('should train a model and predict probabilities', async () => {
//         const predictor = await createPredictor({ data, config });

//         try {
//             const predictions = await predictor.predict(person);

//             assert.equal(predictions.length, 3);

//             predictions.forEach((prediction, index) => {
//                 assert.equal(prediction.index, index);

//                 assert.ok(Number.isFinite(prediction.prob));

//                 assert.ok(
//                     prediction.prob >= 0 && prediction.prob <= 1,
//                     `Invalid probability: ${prediction.prob}`
//                 );
//             });

//             const totalProbability = predictions.reduce(
//                 (sum, prediction) => sum + prediction.prob,
//                 0
//             );

//             assert.ok(
//                 Math.abs(totalProbability - 1) < 0.0001,
//                 'Probabilities should sum to 1'
//             );
//         } finally {
//             predictor.dispose();
//         }
//     });
// });
