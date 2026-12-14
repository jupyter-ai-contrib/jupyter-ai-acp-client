/*
 * Copyright (c) Jupyter Development Team.
 * Distributed under the terms of the Modified BSD License.
 */

import { expect, test } from '@jupyterlab/galata';
import { FixturePersona, installPersonas, TestHelpers } from './test-helpers';

// This suite's working directory and the fake personas installed into it.
const TEST_DIR = 'hidden-config-options';
const PERSONAS = [FixturePersona.HiddenOptions];

/**
 * Verifies that `hidden_config_options` in the server config reaches the
 * persona and the toolbar. The config hides `effort_level` for the
 * "Hidden Options Agent".
 */
test.describe('hidden-config-options', () => {
  test.beforeAll(async ({ request }) => {
    await installPersonas(request, TEST_DIR, PERSONAS);
  });

  test('a hidden option has no control', async ({ page }) => {
    const helpers = new TestHelpers({ dir: TEST_DIR, page });
    await helpers.openChat();
    await helpers.selectPersona(FixturePersona.HiddenOptions);
    await helpers.waitForControls();

    expect(await helpers.controlCount('Model')).toBe(1);
    expect(await helpers.controlCount('Effort Level')).toBe(0);
  });
});
