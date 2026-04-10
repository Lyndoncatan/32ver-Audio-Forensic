"use client"

import { useState } from "react"
import { Card, CardContent } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import {
  Users, Download, ChevronDown, ChevronUp, Clock, BarChart3, Mic2
} from "lucide-react"

// ================================================================
// 10 DISTINCT COLORS FOR UP TO 10 VOICES
// ================================================================
const VOICE_COLORS = [
  "#3b82f6", "#ec4899", "#10b981", "#f59e0b", "#8b5cf6",
  "#06b6d4", "#ef4444", "#84cc16", "#f97316", "#6366f1",
]

function getVoiceColor(voiceNumber: number): string {
  return VOICE_COLORS[(voiceNumber - 1) % VOICE_COLORS.length]
}

// ================================================================
// SINGLE VOICE TRACK — Uses browser's built-in audio controls
// ================================================================
function VoiceTrack({ voice }: { voice: any }) {
  const voiceNumber = voice.voiceNumber || 1
  const color = getVoiceColor(voiceNumber)

  return (
    <Card
      className="bg-slate-950/50 border-slate-800 hover:border-slate-600 transition-all duration-300 group relative overflow-hidden"
      style={{ borderLeftColor: color, borderLeftWidth: "3px" }}
    >
      <div className="absolute top-0 left-0 w-1.5 h-full" style={{ backgroundColor: color }} />

      <CardContent className="p-5 pl-7">
        {/* Header */}
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-3">
            <div
              className="w-12 h-12 rounded-2xl flex items-center justify-center shadow-xl"
              style={{
                background: `linear-gradient(135deg, ${color}30, ${color}10)`,
                border: `2px solid ${color}50`
              }}
            >
              <span className="text-xl font-black" style={{ color }}>
                {voiceNumber}
              </span>
            </div>

            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-lg font-black uppercase tracking-tight" style={{ color }}>
                  Voice {voiceNumber}
                </h3>
                <span
                  className="px-2 py-0.5 rounded text-[8px] font-black tracking-widest uppercase"
                  style={{ backgroundColor: color, color: "#fff" }}
                >
                  🎙 HUMAN
                </span>
              </div>
              <span className="text-[10px] text-slate-400 font-mono">
                ISOLATED • {voice.speakingTime?.toFixed(1)}s speaking time
              </span>
            </div>
          </div>

          {/* Download button */}
          {voice.audioUrl && (
            <a
              href={voice.audioUrl}
              download={`human_voice_${voiceNumber}.wav`}
              className="flex items-center gap-1 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-300 text-xs transition-colors"
            >
              <Download size={14} />
              <span className="hidden sm:inline">Download</span>
            </a>
          )}
        </div>

        {/* ============================================ */}
        {/* NATIVE BROWSER AUDIO PLAYER — guaranteed to work */}
        {/* ============================================ */}
        {voice.audioUrl ? (
          <div className="mb-3 rounded-xl overflow-hidden bg-slate-900/80 p-2">
            <audio
              controls
              preload="metadata"
              src={voice.audioUrl}
              style={{ width: "100%", height: "40px" }}
            >
              Your browser does not support the audio element.
            </audio>
          </div>
        ) : (
          <div className="mb-3 rounded-xl bg-slate-900/80 p-3 text-center text-[10px] text-slate-500 font-mono">
            No audio file available
          </div>
        )}

        {/* Stats */}
        <div className="flex items-center gap-2 flex-wrap">
          <Badge
            variant="outline"
            className="text-[9px] h-5 px-2 border-slate-700/50 bg-slate-900/50 font-bold"
            style={{ color }}
          >
            <Clock className="w-3 h-3 mr-1" />
            {voice.speakingTime?.toFixed(1)}s
          </Badge>
          <Badge
            variant="outline"
            className="text-[9px] h-5 px-2 border-slate-700/50 bg-slate-900/50 font-bold"
            style={{ color }}
          >
            <BarChart3 className="w-3 h-3 mr-1" />
            {voice.speakingPercent}%
          </Badge>
          <Badge
            variant="outline"
            className="text-[9px] h-5 px-2 border-slate-700/50 bg-slate-900/50 font-bold"
            style={{ color }}
          >
            <Mic2 className="w-3 h-3 mr-1" />
            {voice.avgPitchHz?.toFixed(0)} Hz
          </Badge>
          <Badge
            variant="outline"
            className="text-[9px] h-5 px-2 border-slate-700/50 bg-slate-900/50 text-slate-400 font-bold"
          >
            {voice.segmentCount} segments
          </Badge>
        </div>
      </CardContent>
    </Card>
  )
}


// ================================================================
// MAIN VOICE ISOLATION PANEL
// ================================================================
export default function VoiceIsolationPanel({
  audioData,
  voiceIsolationData,
  setVoiceIsolationData,
  isIsolating = false,
  isPlaying = false,
  currentTime = 0
}: {
  audioData: any
  voiceIsolationData: any
  setVoiceIsolationData: (data: any) => void
  isIsolating?: boolean
  isPlaying?: boolean
  currentTime?: number
}) {
  const [showPanel, setShowPanel] = useState(true)
  const voices = voiceIsolationData?.voices || []

  return (
    <div className="w-full space-y-6">
      {/* HEADER */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-4">
          <div className="p-3 rounded-xl bg-gradient-to-br from-blue-600/20 to-purple-600/20 border border-slate-700/50 shadow-lg">
            <Users className="w-7 h-7 text-purple-400" />
          </div>
          <div>
            <h2 className="text-lg font-black uppercase tracking-widest text-slate-100">
              Voice Isolation
            </h2>
            <p className="text-[10px] text-slate-500 font-mono tracking-wide uppercase mt-0.5">
              {voiceIsolationData
                ? `${voices.length} human voice${voices.length !== 1 ? 's' : ''} detected & separated`
                : "Separate individual human voices from audio (up to 10)"
              }
            </p>
          </div>
        </div>

        {voiceIsolationData && (
          <Button
            onClick={() => setShowPanel(!showPanel)}
            variant="ghost"
            size="icon"
            className="h-10 w-10 rounded-xl bg-slate-900 border border-slate-800 hover:bg-slate-800"
          >
            {showPanel ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </Button>
        )}
      </div>

      {/* LOADING */}
      {isIsolating && (
        <Card className="bg-slate-900/80 border-slate-800">
          <CardContent className="p-6 text-center space-y-4">
            <div className="relative w-16 h-16 mx-auto">
              <div className="absolute inset-0 border-4 border-purple-500/20 rounded-full" />
              <div className="absolute inset-0 border-4 border-purple-500 rounded-full border-t-transparent animate-spin" />
            </div>
            <h3 className="text-lg font-bold tracking-tight">Isolating Human Voices</h3>
            <p className="text-slate-400 text-sm">
              Step 1: Removing music &amp; background with Demucs AI...
            </p>
            <p className="text-slate-500 text-xs">
              Step 2: Speaker diarization &amp; separation (up to 10 voices)
            </p>
            <p className="text-slate-600 text-[10px] italic">
              This may take 1-3 minutes depending on audio length
            </p>
          </CardContent>
        </Card>
      )}

      {/* NO DATA */}
      {!voiceIsolationData && !isIsolating && (
        <div className="h-64 border-2 border-dashed border-slate-800 rounded-3xl flex flex-col items-center justify-center text-slate-600">
          <Users className="w-14 h-14 mb-4 opacity-20" />
          <p className="text-xs font-black tracking-[0.3em] uppercase opacity-40">
            Click &quot;Isolate Human Voice&quot; to separate speakers
          </p>
        </div>
      )}

      {/* ERROR STATE */}
      {voiceIsolationData && voiceIsolationData.status === "error" && (
        <Card className="bg-red-950/30 border-red-800/50">
          <CardContent className="p-6 space-y-3">
            <h3 className="text-lg font-bold text-red-400">⚠ Voice Isolation Failed</h3>
            <p className="text-sm text-red-300/80">
              {voiceIsolationData.message || "An unknown error occurred during voice isolation."}
            </p>
            {voiceIsolationData.debug && (
              <div className="bg-slate-950/50 rounded-lg p-3 text-[10px] font-mono text-slate-400 space-y-1 max-h-32 overflow-y-auto">
                {voiceIsolationData.debug.map((line: string, i: number) => (
                  <div key={i}>{line}</div>
                ))}
              </div>
            )}
            <p className="text-[10px] text-slate-500">
              Check the terminal running &quot;npm run dev&quot; for the full error traceback.
            </p>
          </CardContent>
        </Card>
      )}

      {/* VOICE TRACKS */}
      {voiceIsolationData && showPanel && (
        <div className="space-y-6">
          {/* Summary */}
          <div className="grid grid-cols-2 md:grid-cols-3 gap-4">
            <Card className="bg-slate-900/60 border-slate-800">
              <CardContent className="p-4 text-center">
                <div className="text-3xl font-black text-purple-400">{voices.length}</div>
                <div className="text-[9px] font-mono text-slate-500 uppercase tracking-widest mt-1">Voices Detected</div>
              </CardContent>
            </Card>
            <Card className="bg-slate-900/60 border-slate-800">
              <CardContent className="p-4 text-center">
                <div className="text-3xl font-black text-emerald-400">
                  {voiceIsolationData.totalDuration?.toFixed(1) || "—"}s
                </div>
                <div className="text-[9px] font-mono text-slate-500 uppercase tracking-widest mt-1">Total Duration</div>
              </CardContent>
            </Card>
            <Card className="bg-slate-900/60 border-slate-800">
              <CardContent className="p-4 text-center">
                <div className="text-3xl font-black text-cyan-400">
                  {voiceIsolationData.usedDemucs ? "Demucs" : "Basic"}
                </div>
                <div className="text-[9px] font-mono text-slate-500 uppercase tracking-widest mt-1">Separation Engine</div>
              </CardContent>
            </Card>
          </div>

          {/* All Voices */}
          {voices.length > 0 && (
            <div className="space-y-4">
              <div className="flex items-center gap-3">
                <div className="w-8 h-0.5 bg-purple-500 rounded-full" />
                <h3 className="text-xs font-black uppercase tracking-[0.25em] text-purple-400">
                  Separated Human Voices ({voices.length})
                </h3>
                <div className="flex-1 h-0.5 bg-slate-800 rounded-full" />
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {voices.map((voice: any) => (
                  <VoiceTrack key={voice.id} voice={voice} />
                ))}
              </div>
            </div>
          )}

          {/* Timeline */}
          {voiceIsolationData.segments && voiceIsolationData.segments.length > 0 && (
            <Card className="bg-slate-900/40 border-slate-800">
              <CardContent className="p-5">
                <h3 className="text-[10px] font-black uppercase tracking-widest text-slate-400 mb-4 flex items-center gap-2">
                  <Clock className="w-3.5 h-3.5" /> Speaker Timeline
                </h3>
                <div className="relative h-12 bg-slate-950 rounded-lg overflow-hidden border border-slate-800">
                  {voiceIsolationData.segments.map((seg: any, i: number) => {
                    const totalDur = voiceIsolationData.totalDuration || 1
                    const left = (seg.start / totalDur) * 100
                    const width = Math.max(0.5, ((seg.end - seg.start) / totalDur) * 100)
                    const voiceNum = parseInt(seg.speaker?.replace("voice_", "") || "1", 10)
                    const segColor = getVoiceColor(voiceNum)
                    return (
                      <div
                        key={i}
                        className="absolute top-1 bottom-1 rounded-sm opacity-70 hover:opacity-100 transition-opacity cursor-pointer"
                        style={{
                          left: `${left}%`,
                          width: `${width}%`,
                          backgroundColor: segColor,
                          minWidth: "2px"
                        }}
                        title={`${seg.label}: ${seg.start}s — ${seg.end}s`}
                      />
                    )
                  })}
                </div>
                <div className="flex justify-between text-[8px] font-mono text-slate-600 mt-1">
                  <span>0.00s</span>
                  <span>{voiceIsolationData.totalDuration?.toFixed(2)}s</span>
                </div>
                {/* Legend */}
                <div className="flex flex-wrap gap-3 mt-3">
                  {voices.map((v: any) => (
                    <div key={v.id} className="flex items-center gap-1.5">
                      <div className="w-3 h-3 rounded-sm" style={{ backgroundColor: getVoiceColor(v.voiceNumber || 1) }} />
                      <span className="text-[9px] font-mono text-slate-400">Voice {v.voiceNumber || 1}</span>
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>
          )}
        </div>
      )}
    </div>
  )
}
