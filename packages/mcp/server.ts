import { createKevin, type KevinPlaywrightAgent } from '../playwright/index.js';
import { loadModel } from '../core/ai/model-loader.js';
import { normalizePipelineOutput } from '../core/ai/decision-model.js';
import { isAllowedNavigationUrl } from '../core/security/url-policy.js';

export const MCP_TOOLS = [
  {
    name: 'kevin_act',
    description: 'Execute a natural language browser action or compound goal using Kevin System 1 decision engine and Playwright.',
    inputSchema: {
      type: 'object',
      properties: {
        goal: {
          type: 'string',
          description: "Instruction, e.g. 'Click the Checkout button', 'Search for headphones'"
        },
        url: {
          type: 'string',
          description: 'Optional URL to navigate to before performing the action'
        }
      },
      required: ['goal']
    }
  },
  {
    name: 'kevin_observe',
    description: 'Observe current page state, returning interactive candidate elements, accessibility tree, and title.',
    inputSchema: {
      type: 'object',
      properties: {
        url: {
          type: 'string',
          description: 'Optional URL to navigate to before observing'
        }
      }
    }
  },
  {
    name: 'kevin_plan',
    description: 'Plan the next action payload for a goal without executing side-effects.',
    inputSchema: {
      type: 'object',
      properties: {
        goal: {
          type: 'string',
          description: 'The natural language goal to plan next action for'
        },
        url: {
          type: 'string',
          description: 'Optional URL to navigate to before planning'
        }
      },
      required: ['goal']
    }
  },
  {
    name: 'kevin_navigate',
    description: 'Navigate browser to a specified destination URL.',
    inputSchema: {
      type: 'object',
      properties: {
        url: {
          type: 'string',
          description: 'Destination URL'
        }
      },
      required: ['url']
    }
  },
  {
    name: 'kevin_infer',
    description: 'Run pipeline inference using on-device or remote decision models.',
    inputSchema: {
      type: 'object',
      properties: {
        task: {
          type: 'string',
          description: "Inference task (e.g. 'text-classification', 'zero-shot-classification', 'text-generation', 'feature-extraction')"
        },
        input: {
          oneOf: [
            { type: 'string' },
            { type: 'array', items: { type: 'string' } }
          ],
          description: 'Input text string or array of strings to run inference on'
        },
        labels: {
          type: 'array',
          items: { type: 'string' },
          description: 'Candidate labels for classification or zero-shot-classification'
        },
        model: {
          type: 'string',
          description: 'Optional HuggingFace model ID or reference'
        },
        device: {
          type: 'string',
          description: "Device to use (defaults to 'auto')"
        },
        dtype: {
          type: 'string',
          description: 'Optional data type (e.g. fp32, q8, q4)'
        }
      },
      required: ['task', 'input']
    }
  }
];

export interface JsonRpcRequest {
  jsonrpc?: string;
  id?: string | number | null;
  method?: string;
  params?: any;
}

export interface JsonRpcResponse {
  jsonrpc: '2.0';
  id: string | number | null;
  result?: any;
  error?: {
    code: number;
    message: string;
    data?: any;
  };
}

export interface McpContext {
  executeTool: (name: string, args?: Record<string, any>) => Promise<any>;
}

export async function handleJsonRpcRequest(
  message: JsonRpcRequest | any,
  context: McpContext | any = {}
): Promise<JsonRpcResponse | null> {
  if (!message || typeof message !== 'object' || Array.isArray(message)) {
    return {
      jsonrpc: '2.0',
      id: null,
      error: { code: -32700, message: 'Parse error: invalid message payload' }
    };
  }

  const { id, method, params, jsonrpc } = message;

  if (id === undefined) {
    if (typeof method === 'string' && method.startsWith('notifications/')) {
      return null;
    }
    return {
      jsonrpc: '2.0',
      id: null,
      error: { code: -32600, message: 'Invalid Request: missing id' }
    };
  }

  if (id !== null && typeof id !== 'string' && typeof id !== 'number') {
    return {
      jsonrpc: '2.0',
      id: null,
      error: { code: -32600, message: 'Invalid Request: id must be string, number, or null' }
    };
  }

  if (jsonrpc !== '2.0') {
    return {
      jsonrpc: '2.0',
      id,
      error: { code: -32600, message: 'Invalid Request: jsonrpc must be "2.0"' }
    };
  }

  if (typeof method !== 'string' || !method.trim()) {
    return {
      jsonrpc: '2.0',
      id,
      error: { code: -32600, message: 'Invalid Request: method must be a non-empty string' }
    };
  }

  try {
    switch (method) {
      case 'initialize':
        return {
          jsonrpc: '2.0',
          id,
          result: {
            protocolVersion: '2024-11-05',
            capabilities: { tools: {} },
            serverInfo: { name: 'kevin-mcp', version: '0.1.0' }
          }
        };

      case 'ping':
        return { jsonrpc: '2.0', id, result: {} };

      case 'tools/list':
        return {
          jsonrpc: '2.0',
          id,
          result: { tools: MCP_TOOLS }
        };

      case 'tools/call': {
        if (!params || typeof params !== 'object' || Array.isArray(params)) {
          return {
            jsonrpc: '2.0',
            id,
            error: { code: -32602, message: 'Invalid params: params must be an object' }
          };
        }

        const { name } = params;
        if (!name || typeof name !== 'string' || !name.trim()) {
          return {
            jsonrpc: '2.0',
            id,
            error: { code: -32602, message: 'Invalid params: missing required tool name' }
          };
        }

        if (params.arguments === undefined || params.arguments === null || typeof params.arguments !== 'object' || Array.isArray(params.arguments)) {
          return {
            jsonrpc: '2.0',
            id,
            error: { code: -32602, message: 'Invalid params: missing or invalid tool arguments object' }
          };
        }

        const toolArgs = params.arguments;

        let serializedArgs: string;
        try {
          serializedArgs = JSON.stringify(toolArgs);
        } catch {
          return {
            jsonrpc: '2.0',
            id,
            error: { code: -32602, message: 'Invalid params: arguments could not be serialized' }
          };
        }

        if (Buffer.byteLength(serializedArgs, 'utf8') >= 64 * 1024) {
          return {
            jsonrpc: '2.0',
            id,
            error: { code: -32602, message: 'Invalid params: tool arguments size exceeds 64KB limit' }
          };
        }

        if (name === 'kevin_navigate') {
          if (toolArgs.url !== undefined && toolArgs.url !== null && toolArgs.url !== '') {
            const check = isAllowedNavigationUrl(toolArgs.url);
            if (!check.allowed) {
              return {
                jsonrpc: '2.0',
                id,
                error: { code: -32602, message: `Invalid params: ${check.reason || 'Navigation URL is not allowed'}` }
              };
            }
          }
        } else if (['kevin_act', 'kevin_observe', 'kevin_plan'].includes(name)) {
          if (toolArgs.url !== undefined && toolArgs.url !== null && toolArgs.url !== '') {
            const check = isAllowedNavigationUrl(toolArgs.url);
            if (!check.allowed) {
              return {
                jsonrpc: '2.0',
                id,
                error: { code: -32602, message: `Invalid params: ${check.reason || 'Navigation URL is not allowed'}` }
              };
            }
          }
        }

        const toolResult = await context.executeTool(name, toolArgs);
        return {
          jsonrpc: '2.0',
          id,
          result: {
            content: [
              {
                type: 'text',
                text: typeof toolResult === 'string' ? toolResult : JSON.stringify(toolResult, null, 2)
              }
            ],
            isError: false
          }
        };
      }

      default:
        return {
          jsonrpc: '2.0',
          id,
          error: { code: -32601, message: `Method not found: ${method}` }
        };
    }
  } catch (err: any) {
    if (err?.code === -32602) {
      return {
        jsonrpc: '2.0',
        id,
        error: { code: -32602, message: err.message || 'Invalid params' }
      };
    }
    return {
      jsonrpc: '2.0',
      id,
      result: {
        content: [
          {
            type: 'text',
            text: `Error executing tool: ${err?.message || String(err)}`
          }
        ],
        isError: true
      }
    };
  }
}

export class KevinMcpServer {
  public options: any;
  public page: any;
  public browser: any;
  public kevin: KevinPlaywrightAgent | null;

  constructor(options: any = {}) {
    this.options = options;
    this.page = options.page || null;
    this.browser = options.browser || null;
    this.kevin = null;
  }

  async getPage(): Promise<any> {
    if (this.page) return this.page;

    const { chromium } = await (import('playwright') as Promise<any>);
    const launchOptions = {
      headless: this.options.headless !== false,
      ...(this.options.executablePath ? { executablePath: this.options.executablePath } : {})
    };

    this.browser = await chromium.launch(launchOptions);
    this.page = await this.browser.newPage();
    return this.page;
  }

  async getKevin(): Promise<KevinPlaywrightAgent> {
    if (this.kevin) return this.kevin;
    const page = await this.getPage();
    this.kevin = await createKevin(page, this.options);
    return this.kevin;
  }

  async executeTool(name: string, args: Record<string, any> = {}): Promise<any> {
    if (name === 'kevin_infer') {
      if (!args.task || typeof args.task !== 'string' || !args.task.trim()) throw new Error('Missing required argument: task');
      if (
        args.input === undefined ||
        args.input === null ||
        (typeof args.input !== 'string' && !Array.isArray(args.input)) ||
        (typeof args.input === 'string' && !args.input.trim())
      ) {
        throw new Error('Missing required argument: input');
      }

      const device = args.device || 'auto';
      const modelRef = args.model;
      const task = args.task;
      const dtype = args.dtype;

      const loader = this.options?.loadModel || loadModel;
      const pipe = await loader({
        model: modelRef,
        task,
        device,
        dtype
      });

      let raw: any;
      if (task === 'zero-shot-classification') {
        const labels = args.labels || ['click', 'type', 'navigate', 'scroll', 'extract', 'press_key', 'hover', 'back', 'done'];
        raw = await pipe(args.input, labels);
      } else if (task === 'text-generation') {
        raw = await pipe(args.input, { max_new_tokens: 128 });
      } else if (task === 'feature-extraction') {
        raw = await pipe(args.input, { pooling: 'mean', normalize: true });
      } else {
        raw = await pipe(args.input);
      }

      const normalized = normalizePipelineOutput(task, raw);
      return normalized;
    }

    if (name === 'kevin_navigate') {
      if (!args.url || typeof args.url !== 'string' || !args.url.trim()) throw new Error('Missing required argument: url');
      const check = isAllowedNavigationUrl(args.url);
      if (!check.allowed) {
        const err: any = new Error(`Invalid params: ${check.reason || 'Navigation URL is not allowed'}`);
        err.code = -32602;
        throw err;
      }
    } else if (['kevin_act', 'kevin_observe', 'kevin_plan'].includes(name)) {
      if (args.url !== undefined && args.url !== null && args.url !== '') {
        const check = isAllowedNavigationUrl(args.url);
        if (!check.allowed) {
          const err: any = new Error(`Invalid params: ${check.reason || 'Navigation URL is not allowed'}`);
          err.code = -32602;
          throw err;
        }
      }
    }

    const page = await this.getPage();
    const kevin = await this.getKevin();

    if (args.url && (name !== 'kevin_navigate' || typeof page.goto === 'function')) {
      if (typeof page.goto === 'function') {
        await page.goto(args.url, { waitUntil: 'domcontentloaded', timeout: 15000 }).catch(() => {});
      }
    }

    switch (name) {
      case 'kevin_act': {
        if (!args.goal || typeof args.goal !== 'string' || !args.goal.trim()) throw new Error('Missing required argument: goal');
        return await kevin.act(args.goal);
      }

      case 'kevin_observe': {
        return await kevin.observe();
      }

      case 'kevin_plan': {
        if (!args.goal || typeof args.goal !== 'string' || !args.goal.trim()) throw new Error('Missing required argument: goal');
        return await kevin.plan(args.goal);
      }

      case 'kevin_navigate': {
        if (!args.url || typeof args.url !== 'string' || !args.url.trim()) throw new Error('Missing required argument: url');
        const check = isAllowedNavigationUrl(args.url);
        if (!check.allowed) {
          const err: any = new Error(`Invalid params: ${check.reason || 'Navigation URL is not allowed'}`);
          err.code = -32602;
          throw err;
        }
        if (typeof page.goto === 'function') {
          await page.goto(args.url, { waitUntil: 'domcontentloaded', timeout: 15000 });
        }
        return { success: true, url: args.url, message: `Navigated to ${args.url}` };
      }

      default:
        throw new Error(`Unsupported tool: ${name}`);
    }
  }

  async handleMessage(message: JsonRpcRequest | any): Promise<JsonRpcResponse | null> {
    return handleJsonRpcRequest(message, {
      executeTool: (name: string, args?: Record<string, any>) => this.executeTool(name, args)
    });
  }

  async close(): Promise<void> {
    if (this.browser) {
      await this.browser.close().catch(() => {});
      this.browser = null;
    }
    this.page = null;
    this.kevin = null;
  }
}
