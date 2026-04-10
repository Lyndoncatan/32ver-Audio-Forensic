import { type NextRequest, NextResponse } from "next/server";
import { spawn } from "child_process";
import path from "path";
import fs from "fs";
import os from "os";

export const maxDuration = 600;

async function runPython(scriptName: string, args: string[]): Promise<any> {
  return new Promise((resolve, reject) => {
    const scriptPath = path.join(process.cwd(), "scripts", scriptName);
    console.log(`[VoiceIsolator] Spawning: python "${scriptPath}" ${args.join(" ")}`);

    const python = spawn("python", [`"${scriptPath}"`, ...args], {
      shell: true,
      windowsHide: true,
    });

    let stdout = "";
    let stderr = "";

    // 15 minute timeout for CPU processing (Demucs + ECAPA-TDNN)
    const timeout = setTimeout(() => {
      console.error(`[VoiceIsolator] Timeout executing ${scriptName} after 15 minutes`);
      python.kill();
      reject(new Error(`Timeout executing ${scriptName}. The operation took too long. Try a shorter audio file (under 3 minutes).`));
    }, 900000);

    python.stdout.on("data", (data) => (stdout += data.toString()));
    python.stderr.on("data", (data) => {
      const msg = data.toString();
      stderr += msg;
      console.error(msg);
    });

    python.on("close", (code) => {
      clearTimeout(timeout);
      if (code !== 0) {
        console.error(`[VoiceIsolator] Process exited with code ${code}`);
        console.error(`[VoiceIsolator] Stderr: ${stderr}`);
      }

      try {
        const start = stdout.indexOf("{");
        const end = stdout.lastIndexOf("}");
        if (start === -1) {
          return reject(new Error(stderr || "No JSON found in Python output"));
        }
        resolve(JSON.parse(stdout.substring(start, end + 1)));
      } catch (e: any) {
        reject(new Error(`Parse error: ${e.message}. Output: ${stdout.substring(0, 100)}...`));
      }
    });

    python.on("error", (err) => {
      clearTimeout(timeout);
      reject(err);
    });
  });
}

export async function POST(request: NextRequest) {
  let tempFilePath = "";

  try {
    const { audioData, filename } = await request.json();

    const jobID = filename
      ? filename.replace(/[^a-z0-9]/gi, "_").toLowerCase()
      : `job_${Date.now()}`;

    const tempDir = os.tmpdir();
    tempFilePath = path.join(tempDir, `${jobID}_voice_input.wav`);
    fs.writeFileSync(tempFilePath, Buffer.from(audioData, "base64"));

    const outputDir = path.join(process.cwd(), "public", "separated_audio");
    if (!fs.existsSync(outputDir)) fs.mkdirSync(outputDir, { recursive: true });

    // Run the voice isolator script
    const result = await runPython("voice_isolator.py", [
      `"${tempFilePath}"`,
      `"${outputDir}"`,
      `"${jobID}"`,
    ]);

    return NextResponse.json(result);
  } catch (error: any) {
    console.error("Voice Isolation Error:", error.message);

    // Return the actual error — don't hide it behind fake data
    return NextResponse.json({
      status: "error",
      voiceCount: 0,
      voices: [],
      segments: [],
      totalDuration: 0,
      separationMethod: "error",
      usedDemucs: false,
      message: error.message || "Voice isolation failed",
      debug: [
        `Error: ${error.message}`,
        "Check the terminal/console for full Python traceback.",
      ],
    });
  } finally {
    if (tempFilePath && fs.existsSync(tempFilePath)) {
      try {
        fs.unlinkSync(tempFilePath);
      } catch (e) {}
    }
  }
}
