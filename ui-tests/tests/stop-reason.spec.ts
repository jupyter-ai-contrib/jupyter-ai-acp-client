/*
 * Copyright (c) Jupyter Development Team.
 * Distributed under the terms of the Modified BSD License.
 */

import { expect, test } from '@jupyterlab/galata';
import { FixturePersona, installPersonas, TestHelpers } from './test-helpers';

// This suite's working directory and the fake persona installed into it.
const TEST_DIR = 'stop-reason';
const PERSONAS = [FixturePersona.MaxTokens];

const MESSAGE = '.jp-chat-rendered-message';

/**
 * Verifies the chat tells the user why a response stopped early: the MaxTokens
 * fixture replies "hello" and ends every turn with the `max_tokens` stop reason.
 */
test.describe('stop-reason', () => {
  test.beforeAll(async ({ request }) => {
    await installPersonas(request, TEST_DIR, PERSONAS);
  });

  test('shows a notice after a reply that stops on max tokens', async ({
    page
  }) => {
    const helpers = new TestHelpers({ dir: TEST_DIR, page });
    const chat = await helpers.openChat();
    await helpers.selectPersona(FixturePersona.MaxTokens);

    await helpers.send('hi there');

    // The human message, the agent reply, then the notice as its own message.
    const messages = chat.locator(MESSAGE);
    await expect(messages).toHaveCount(3, { timeout: 30000 });
    await expect(messages.nth(1)).toContainText('hello');
    await expect(messages.nth(2)).toContainText(
      'reached the maximum number of tokens'
    );
  });
});
