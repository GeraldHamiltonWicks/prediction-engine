import test from 'node:test';
import assert from 'node:assert/strict';

import { defaultConfig, resolveConfig } from './default-config.js';

test('resolveConfig', async (t) => {
    await t.test('should require dataConfig.target', () => {
        assert.throws(() => resolveConfig({}), /target is required/);
    });

    await t.test('should fill in defaults for everything not provided', () => {
        const config = resolveConfig({ dataConfig: { target: 'y' } });

        assert.equal(config.dataConfig.target, 'y');
        assert.deepEqual(config.dataConfig.ignore, ['id']);
        assert.deepEqual(config.modelConfig, defaultConfig.modelConfig);
        assert.deepEqual(config.trainingConfig, defaultConfig.trainingConfig);
    });

    await t.test('should deep-merge objects and replace arrays', () => {
        const config = resolveConfig({
            dataConfig: { target: 'y' },
            modelConfig: { hiddenLayers: [{ units: 4, activation: 'tanh' }] },
            trainingConfig: { fit: { epochs: 7 } }
        });

        assert.deepEqual(config.modelConfig.hiddenLayers, [{ units: 4, activation: 'tanh' }]);
        assert.equal(config.trainingConfig.fit.epochs, 7);
        // Untouched sibling options keep their defaults.
        assert.equal(config.trainingConfig.fit.shuffle, true);
        assert.equal(config.trainingConfig.compile.loss, 'categoricalCrossentropy');
    });

    await t.test('should treat null overrides as "use defaults" and not mutate defaults', () => {
        const config = resolveConfig({ dataConfig: { target: 'y' }, trainingConfig: null });

        assert.deepEqual(config.trainingConfig, defaultConfig.trainingConfig);
        assert.equal(defaultConfig.dataConfig.target, null);
    });
});