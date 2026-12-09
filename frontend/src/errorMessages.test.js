import assert from 'node:assert/strict';
import { ApiError } from './api/client.js';
import { userFacingError } from './errorMessages.js';

assert.match(userFacingError(new Error('Nie można połączyć się z API.')), /Sprawdź, czy backend działa/);
assert.match(userFacingError(new ApiError(404, 'Conversation not found'), 'history'), /nie jest już dostępna/);
assert.match(userFacingError(new ApiError(409, 'changed'), 'send'), /Odśwież rozmowę przed ponowieniem/);
assert.match(userFacingError(new ApiError(413, 'too large'), 'send'), /limicie kontekstu/);
const serverError = userFacingError(new ApiError(500, 'Text generation failed'), 'send');
assert.match(serverError, /Model nie wygenerował odpowiedzi/);
assert.doesNotMatch(serverError, /Text generation failed/);
assert.match(userFacingError(new ApiError(500, 'Text generation failed'), 'create'), /Serwer napotkał problem/);
assert.match(userFacingError(new ApiError(422, 'validation detail'), 'send'), /API odrzuciło wiadomość/);
assert.match(userFacingError(new ApiError(429, 'queue full'), 'send'), /Poczekaj chwilę/);
console.log('✓ connection, HTTP and generation errors are translated to clear messages');
