// fixed-agent-raw.js
import { GoogleGenAI } from "@google/genai";
import readlineSync from "readline-sync";
import { exec } from "child_process";
import { promisify } from "util";
import os from "os";
import fs from "fs";
import path from "path";

const platform = os.platform();
const asyncExecute = promisify(exec);
const History = [];

// Use env var for API key
const ai = new GoogleGenAI({ apiKey:"Your Google gemini API KEY"});

// small sleep helper
function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

/**
 * executeCommand tool
 * Supports:
 *  - WRITE_RAW::path::file contents  => writes raw utf8 contents directly to disk (no encoding)
 *  - Any other string => executed as shell command via exec
 */
async function executeCommand({ command }) {
  try {
    if (typeof command !== "string") {
      return "Error: command must be a string";
    }

    // RAW WRITE wrapper (no encoding). Format:
    // WRITE_RAW::<relative-or-absolute-path>::<raw-file-content>
    if (command.startsWith("WRITE_RAW::")) {
      const parts = command.split("::");
      if (parts.length < 3) {
        return "Error: WRITE_RAW wrapper malformed. Expected WRITE_RAW::path::content";
      }

      const filePath = parts[1];
      // Join rest as file content (in case '::' appears in content)
      const fileContent = parts.slice(2).join("::");

      try {
        const fullPath = path.resolve(filePath);
        const dir = path.dirname(fullPath);
        fs.mkdirSync(dir, { recursive: true });
        // Write raw content as UTF-8 exactly as provided
        fs.writeFileSync(fullPath, fileContent, { encoding: "utf8" });
        return `Success: Wrote file ${fullPath}`;
      } catch (err) {
        return `Error: failed to write file ${filePath} -> ${err.message || String(err)}`;
      }
    }

    // Otherwise execute as a shell command
    const { stdout, stderr } = await asyncExecute(command);

    // Note: some tools write to stderr even when successful — still return both for validation.
    if (stderr && stderr.trim() !== "") {
      return `Success (stderr): ${stderr}\nStdout: ${stdout || ""}`;
    }
    return `Success: ${stdout || ""} || Task executed completely`;
  } catch (error) {
    // Provide useful error strings for the model to analyze
    if (error && error.stderr) return `Error: ${error.stderr}`;
    if (error && error.message) return `Error: ${error.message}`;
    return `Error: ${String(error)}`;
  }
}

const executeCommandDeclaration = {
  name: "executeCommand",
  description:
    "Execute a single terminal/shell command. A command can be to create a folder, file, write on a file, edit the file or delete the file",
  parameters: {
    type: "OBJECT",
    properties: {
      command: {
        type: "STRING",
        description:
          'A single terminal command (eg: "mkdir calculator") or WRITE_RAW::path::content to write raw file content directly.',
      },
    },
    required: ["command"],
  },
};

const availableTools = {
  executeCommand,
};

async function runAgent(userProblem) {
  History.push({
    role: "user",
    parts: [{ text: userProblem }],
  });

  while (true) {
    // generateContent with retry/backoff
    let response;
    let retries = 0;
    const maxRetries = 5;
    const baseDelay = 2000;

    while (true) {
      try {
        response = await ai.models.generateContent({
          model: "gemini-2.5-flash",
          contents: History,
          config: {
            systemInstruction: `You are an expert AI agent specializing in automated frontend web development. Your goal is to build a complete, functional frontend for a website based on the user's request. You operate by executing terminal commands one at a time using the 'executeCommand' tool.

Your user's operating system is: ${platform}

Workflow:
1) PLAN: Decide on the single next command to execute.
2) EXECUTE: Call the executeCommand tool with that single command.
3) VALIDATE: Examine the returned result (it will start with "Success:" or "Error:") and plan the next step.
4) REPEAT: Continue until task is complete.

CRITICAL (File writes — RAW, no encoding):
- To write full multi-line files directly (no encoding), you MUST use the RAW wrapper:
    WRITE_RAW::<path-to-file>::<raw-file-contents>
  Example:
    { "command": "WRITE_RAW::todo-list\\\\index.html::<!DOCTYPE html>\\n<html>\\n  <head>...</head>\\n</html>" }

- The host will write the provided content exactly as UTF-8 to disk. Do NOT attempt to use here-strings or powershell command wrappers for writing content — that causes escaping/quoting issues.
- For read/validate steps, use shell commands (e.g., powershell.exe -Command "Get-Content 'todo-list\\\\index.html' -Raw" or type todo-list\\\\index.html)

Standard Project Plan (unless user overrides):
1. mkdir "project-name"
2. dir
3. Create files (can use New-Item or WRITE_RAW for content)
4. Populate index.html -> use WRITE_RAW::path::content
5. Validate -> Get-Content / type
6. Populate style.css -> WRITE_RAW
7. Validate
8. Populate script.js -> WRITE_RAW
9. Validate

Final Step (mandatory):
When finished, return a plain text summary like:
Summary: Created "project-name" with index.html, style.css, and script.js; populated and validated all files.
`,
            tools: [{ functionDeclarations: [executeCommandDeclaration] }],
          },
        });
        break;
      } catch (err) {
        const errMsg = (err && (err.message || JSON.stringify(err))) || String(err);
        if ((errMsg.toLowerCase().includes("quota") || errMsg.includes("429")) && retries < maxRetries) {
          const delay = baseDelay * Math.pow(2, retries);
          console.warn(`Rate limited by API. Retrying after ${delay}ms... (${retries + 1}/${maxRetries})`);
          await sleep(delay);
          retries++;
          continue;
        } else {
          console.error("AI generation error:", errMsg);
          History.push({
            role: "model",
            parts: [{ text: `Error generating content: ${errMsg}` }],
          });
          return;
        }
      }
    } // end generateContent retry loop

    // If model asked to call a function/tool
    if (response.functionCalls && response.functionCalls.length > 0) {
      console.log(response.functionCalls);
      const { name, args } = response.functionCalls[0];

      const funCall = availableTools[name];
      if (!funCall) {
        const txt = `Error: requested tool "${name}" not found`;
        History.push({ role: "model", parts: [{ text: txt }] });
        console.error(txt);
        break;
      }

      const result = await funCall(args);

      const functionResponsePart = {
        name: name,
        response: {
          result: result,
        },
      };

      History.push({
        role: "model",
        parts: [{ functionCall: response.functionCalls[0] }],
      });

      History.push({
        role: "user",
        parts: [{ functionResponse: functionResponsePart }],
      });

      // loop continues so model can validate the result and plan next step
    } else {
      // No function calls: model returned a plain-text response (likely final summary)
      History.push({ role: "model", parts: [{ text: response.text }] });
      console.log(response.text);
      break;
    }
  } // end while(true)
}

async function main() {
  console.log("I am a cursor: let's create a website");
  while (true) {
    const userProblem = readlineSync.question("Ask me anything--> ");
    try {
      await runAgent(userProblem);
    } catch (err) {
      console.error("Error in runAgent:", err);
    }
  }
}

main().catch((err) => {
  console.error("Fatal error:", err);
  process.exit(1);
});
