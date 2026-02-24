"use client"

import { useState, useCallback, useRef, useEffect, type DragEvent } from "react"
import { motion, AnimatePresence } from "framer-motion"
import {
  Activity,
  Cpu,
  Upload,
  FolderOpen,
  X,
  CheckCircle2,
  FileIcon,
  Sparkles,
  Loader2,
  FileText,
  Copy,
  Check,
  Dna,
  BrainCircuit,
  Scissors,
  Pill,
  ShieldPlus,
  AlertTriangle,
  FileOutput,
  HardDrive,
  Image as ImageIcon,
  ClipboardList
} from "lucide-react"

// ─── Types ──────────────────────────────────────────────────────

interface OutputSection {
  icon: "diagnosis" | "surgical" | "pharmacotherapy" | "adjuvant" | "warning"
  title: string
  content: string
}

interface ImageGallery {
  mri: string[] | null;
  pathology: string[] | null;
}

// ─── Icon Maps ──────────────────────────────────────────────────

const iconMap = {
  diagnosis: Dna,
  surgical: Scissors,
  pharmacotherapy: Pill,
  adjuvant: ShieldPlus,
  warning: AlertTriangle,
}

const iconColorMap = {
  diagnosis: "text-cyan-400",
  surgical: "text-rose-400",
  pharmacotherapy: "text-amber-400",
  adjuvant: "text-emerald-400",
  warning: "text-orange-400",
}

const bgColorMap = {
  diagnosis: "bg-cyan-500/10",
  surgical: "bg-rose-500/10",
  pharmacotherapy: "bg-amber-500/10",
  adjuvant: "bg-emerald-500/10",
  warning: "bg-orange-500/10",
}

// ─── Header ─────────────────────────────────────────────────────

function Header({ aiStatus }: { aiStatus: 'offline' | 'loading' | 'online' | 'processing' }) {

  let statusConfig = {
    text: "Offline / Disconnected", textColor: "text-red-500", pingColor: "bg-red-500/50", dotColor: "bg-red-500", Icon: Activity
  };

  if (aiStatus === 'loading') {
    statusConfig = { text: "Booting Engine...", textColor: "text-amber-400", pingColor: "bg-amber-400/75", dotColor: "bg-amber-500", Icon: Loader2 };
  } else if (aiStatus === 'online') {
    statusConfig = { text: "Professor AI: Online", textColor: "text-emerald-400", pingColor: "bg-emerald-400/75", dotColor: "bg-emerald-500", Icon: CheckCircle2 };
  } else if (aiStatus === 'processing') {
    statusConfig = { text: "Analyzing Patient...", textColor: "text-cyan-400", pingColor: "bg-cyan-400/75", dotColor: "bg-cyan-500", Icon: Cpu };
  }

  return (
    <motion.header
      initial={{ opacity: 0, y: -20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.6, ease: "easeOut" }}
      className="flex items-center justify-between px-6 py-4 glass rounded-xl"
    >
      <div className="flex items-center gap-3">
        <div className="relative flex items-center justify-center w-10 h-10 rounded-lg bg-cyan-500/10 border border-cyan-500/20">
          <Cpu className="w-5 h-5 text-primary" />
          <div className="absolute inset-0 rounded-lg bg-cyan-500/5 blur-sm" />
        </div>
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-glow-gradient">
            OncoGemma
          </h1>
          <p className="text-xs text-muted-foreground tracking-wide uppercase">
            Advanced Oncology AI Assistant
          </p>
        </div>
      </div>

      <div className="flex items-center gap-2 px-3 py-1.5 rounded-full glass border border-border/50">
        <statusConfig.Icon className={`w-3.5 h-3.5 ${statusConfig.textColor} ${aiStatus === 'loading' ? 'animate-spin' : ''}`} />
        <span className={`text-xs font-medium ${statusConfig.textColor}`}>
          {statusConfig.text}
        </span>
        <span className="relative flex h-2 w-2 ml-1">
          {aiStatus !== 'offline' && (
            <span className={`animate-ping absolute inline-flex h-full w-full rounded-full ${statusConfig.pingColor} opacity-75`} />
          )}
          <span className={`relative inline-flex rounded-full h-2 w-2 ${statusConfig.dotColor}`} />
        </span>
      </div>
    </motion.header>
  )
}

// ─── Folder Drop Zone ───────────────────────────────────────────

function FolderDropZone({
  files,
  onFilesChange,
}: {
  files: File[]
  onFilesChange: (files: File[]) => void
}) {
  const [isDragging, setIsDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  const handleDragOver = useCallback((e: DragEvent) => {
    e.preventDefault()
    setIsDragging(true)
  }, [])

  const handleDragLeave = useCallback((e: DragEvent) => {
    e.preventDefault()
    setIsDragging(false)
  }, [])

  const handleDrop = useCallback(
    (e: DragEvent) => {
      e.preventDefault()
      setIsDragging(false)
      const droppedFiles = Array.from(e.dataTransfer.files)
      if (droppedFiles.length > 0) {
        onFilesChange(droppedFiles)
      }
    },
    [onFilesChange]
  )

  const handleClick = useCallback(() => {
    inputRef.current?.click()
  }, [])

  const handleInputChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const selectedFiles = e.target.files ? Array.from(e.target.files) : []
      if (selectedFiles.length > 0) {
        onFilesChange(selectedFiles)
      }
    },
    [onFilesChange]
  )

  const handleClear = useCallback(
    (e: React.MouseEvent) => {
      e.stopPropagation()
      onFilesChange([])
      if (inputRef.current) {
        inputRef.current.value = ""
      }
    },
    [onFilesChange]
  )

  const totalSize = files.reduce((acc, f) => acc + f.size, 0)
  const hasFiles = files.length > 0

  return (
    <div className="flex flex-col gap-2 h-full">
      {/* @ts-expect-error webkitdirectory is a non-standard HTML attribute */}
      <input
        ref={inputRef}
        type="file"
        className="hidden"
        onChange={handleInputChange}
        webkitdirectory=""
        directory=""
        multiple
      />

      <motion.div
        whileHover={hasFiles ? {} : { scale: 1.01 }}
        whileTap={{ scale: 0.99 }}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={hasFiles ? undefined : handleClick}
        className={`
          relative flex flex-col items-center justify-center gap-3 p-8 rounded-xl
          border-2 border-dashed transition-all duration-300 h-full min-h-[220px]
          ${hasFiles
            ? "border-emerald-500/40 bg-emerald-500/5"
            : isDragging
              ? "border-primary/60 bg-primary/10"
              : "border-muted-foreground/20 bg-input hover:border-primary/40 hover:bg-primary/5 cursor-pointer"
          }
        `}
      >
        {hasFiles ? (
          <>
            <CheckCircle2 className="w-8 h-8 text-emerald-400" />
            <div className="text-center">
              <p className="text-sm font-medium text-foreground">
                {files.length} file{files.length !== 1 ? "s" : ""} selected (UI Mode)
              </p>
              <p className="text-xs text-muted-foreground mt-1">
                Total size: {(totalSize / 1024 / 1024).toFixed(2)} MB
              </p>
            </div>

            <div className="w-full mt-2 max-h-[100px] overflow-y-auto flex flex-col gap-1">
              {files.map((file, index) => (
                <div
                  key={`${file.name}-${index}`}
                  className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-muted/30 text-xs"
                >
                  <FileIcon className="w-3 h-3 text-muted-foreground shrink-0" />
                  <span className="truncate text-foreground/80">
                    {file.name}
                  </span>
                  <span className="text-muted-foreground ml-auto shrink-0">
                    {(file.size / 1024).toFixed(0)} KB
                  </span>
                </div>
              ))}
            </div>

            <button
              onClick={handleClear}
              className="absolute top-2 right-2 p-1.5 rounded-full hover:bg-destructive/20 transition-colors"
              aria-label="Clear all files"
            >
              <X className="w-4 h-4 text-muted-foreground hover:text-destructive" />
            </button>
          </>
        ) : (
          <>
            <div
              className={`p-4 rounded-lg transition-colors duration-300 ${isDragging ? "bg-primary/20" : "bg-muted/50"
                }`}
            >
              {isDragging ? (
                <Upload className="w-7 h-7 text-primary" />
              ) : (
                <FolderOpen className="w-7 h-7 text-muted-foreground" />
              )}
            </div>
            <div className="text-center">
              <p className="text-sm font-medium text-foreground">
                Drop Patient Folder Here
              </p>
              <p className="text-xs text-muted-foreground mt-1">
                (Visual check only - processing occurs locally)
              </p>
            </div>
          </>
        )}
      </motion.div>
    </div>
  )
}

// ─── Input Panel ────────────────────────────────────────────────

function InputPanel({
  patientFiles,
  localPath,
  otherInfo,
  isLoading,
  aiStatus,
  onPatientFilesChange,
  onLocalPathChange,
  onOtherInfoChange,
  onGenerate,
}: {
  patientFiles: File[]
  localPath: string
  otherInfo: string
  isLoading: boolean
  aiStatus: string
  onPatientFilesChange: (files: File[]) => void
  onLocalPathChange: (path: string) => void
  onOtherInfoChange: (value: string) => void
  onGenerate: () => void
}) {
  const canGenerate = localPath.trim().length > 0 && aiStatus !== 'offline' && aiStatus !== 'loading'

  return (
    <motion.div
      initial={{ opacity: 0, y: -20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay: 0.2, ease: "easeOut" }}
      className="flex flex-col gap-4"
    >
      <div className="flex items-center gap-2 mb-2">
        <FileText className="w-4 h-4 text-primary" />
        <h2 className="text-sm font-semibold uppercase tracking-wider text-muted-foreground">
          Patient Data Input
        </h2>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-1">
          <FolderDropZone
            files={patientFiles}
            onFilesChange={onPatientFilesChange}
          />
        </div>

        <div className="lg:col-span-2 flex flex-col gap-4">
          <div className="flex flex-col gap-2">
            <label className="text-xs font-medium text-primary uppercase tracking-wider flex items-center gap-2">
              <HardDrive className="w-4 h-4" />
              Absolute Folder Path (Required for Processing)
            </label>
            <input
              type="text"
              value={localPath}
              onChange={(e) => onLocalPathChange(e.target.value)}
              placeholder="e.g. D:\CancerAiAssistant\dataset\Patient_1"
              className="w-full rounded-xl bg-input border border-border p-3 text-sm text-foreground placeholder:text-muted-foreground/50 focus:outline-none focus:ring-2 focus:ring-primary/40 focus:border-primary/40 transition-all duration-200"
              disabled={isLoading}
            />
          </div>

          <div className="flex flex-col gap-2 flex-1">
            <label
              htmlFor="other-info"
              className="text-xs font-medium text-muted-foreground uppercase tracking-wider"
            >
              Other Info / Doctor Notes
            </label>
            <textarea
              id="other-info"
              value={otherInfo}
              onChange={(e) => onOtherInfoChange(e.target.value)}
              placeholder="Enter additional patient context, clinical history, genomic markers..."
              className="flex-1 min-h-[100px] w-full rounded-xl bg-input border border-border p-4 text-sm text-foreground placeholder:text-muted-foreground/50 resize-none focus:outline-none focus:ring-2 focus:ring-primary/40 focus:border-primary/40 transition-all duration-200"
              disabled={isLoading}
            />
          </div>

          <motion.button
            whileHover={
              canGenerate && !isLoading
                ? { scale: 1.01, boxShadow: "0 0 20px rgba(6, 182, 212, 0.2)" }
                : {}
            }
            whileTap={canGenerate && !isLoading ? { scale: 0.98 } : {}}
            onClick={onGenerate}
            disabled={!canGenerate || isLoading}
            className={`
              relative w-full py-3 px-6 rounded-xl font-semibold text-sm tracking-wide
              transition-all duration-300 overflow-hidden mt-1
              ${canGenerate && !isLoading
                ? "bg-gradient-to-r from-cyan-500 to-blue-600 text-white shadow-lg shadow-cyan-500/20 cursor-pointer"
                : "bg-muted text-muted-foreground cursor-not-allowed opacity-50"
              }
            `}
          >
            <span className="relative z-10 flex items-center justify-center gap-2">
              {isLoading ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Reading Local Drive & Analyzing...
                </>
              ) : (
                <>
                  <Sparkles className="w-4 h-4" />
                  Generate Treatment Plan
                </>
              )}
            </span>
            {canGenerate && !isLoading && (
              <div className="absolute inset-0 bg-gradient-to-r from-cyan-400 to-blue-500 opacity-0 hover:opacity-100 transition-opacity duration-300" />
            )}
          </motion.button>
        </div>
      </div>
    </motion.div>
  )
}

// ─── Skeleton Loader ────────────────────────────────────────────

function SkeletonLoader() {
  return (
    <div className="flex flex-col gap-8 p-2">
      {[1, 2, 3].map((i) => (
        <div key={i} className="flex flex-col gap-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-muted skeleton-shimmer" />
            <div className="h-5 w-56 rounded-md bg-muted skeleton-shimmer" />
          </div>
          <div className="flex flex-col gap-3 pl-14">
            <div className="h-3.5 w-full rounded bg-muted skeleton-shimmer" />
            <div className="h-3.5 w-11/12 rounded bg-muted skeleton-shimmer" />
            <div className="h-3.5 w-4/5 rounded bg-muted skeleton-shimmer" />
            <div className="h-3.5 w-5/6 rounded bg-muted skeleton-shimmer" />
          </div>
        </div>
      ))}
    </div>
  )
}

// ─── Empty State ────────────────────────────────────────────────

function EmptyState() {
  return (
    <div className="flex flex-col items-center justify-center h-full gap-4 py-20">
      <motion.div
        animate={{ rotate: [0, 5, -5, 0] }}
        transition={{ repeat: Infinity, duration: 6, ease: "easeInOut" }}
        className="relative"
      >
        <div className="p-6 rounded-3xl bg-primary/5 border border-primary/10">
          <BrainCircuit className="w-14 h-14 text-primary/40" />
        </div>
        <div className="absolute -inset-2 rounded-3xl bg-primary/5 blur-2xl" />
      </motion.div>
      <div className="text-center mt-4">
        <p className="text-base font-semibold text-muted-foreground">
          Awaiting patient data path...
        </p>
        <p className="text-sm text-muted-foreground/60 mt-2 max-w-md mx-auto">
          Provide the absolute folder path above. The Professor AI will synthesize clinical, genomic, and imaging data into an elite treatment roadmap.
        </p>
      </div>
    </div>
  )
}

// ─── Output Panel ───────────────────────────────────────────────

function OutputPanel({
  isLoading,
  output,
  images,
  clinicalData
}: {
  isLoading: boolean
  output: OutputSection[] | null
  images: ImageGallery
  clinicalData: string | null
}) {
  const [copied, setCopied] = useState(false)

  const handleCopy = async () => {
    if (!output) return
    const text = output.map((s) => `${s.title}\n${s.content}`).join("\n\n")
    await navigator.clipboard.writeText(text)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  /* 🎯 Magic function to convert Markdown to beautiful UI elements */
  const renderFormattedText = (text: string) => {
    return text.split('\n').map((line, index) => {
      const isBullet = line.trim().startsWith('* ') || line.trim().startsWith('- ');
      const cleanLine = isBullet ? line.replace(/^[\*\-]\s*/, '') : line;

      const parts = cleanLine.split(/(\*\*.*?\*\*)/g);

      const formattedLine = parts.map((part, i) => {
        if (part.startsWith('**') && part.endsWith('**')) {
          return (
            <strong key={i} className="text-foreground font-semibold tracking-wide bg-primary/10 px-1 rounded-sm">
              {part.slice(2, -2)}
            </strong>
          );
        }
        return part;
      });

      if (isBullet) {
        return (
          <div key={index} className="flex gap-3 mt-3 items-start">
            <span className="text-cyan-400 mt-1 flex-shrink-0">•</span>
            <span className="leading-relaxed text-muted-foreground/90">{formattedLine}</span>
          </div>
        );
      }

      return (
        <p key={index} className="mt-3 leading-relaxed text-muted-foreground/90 text-justify">
          {formattedLine}
        </p>
      );
    });
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 30 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay: 0.3, ease: "easeOut" }}
      className="flex flex-col gap-6 h-full"
    >
      <div className="flex items-center justify-between pb-4 border-b border-border/50">
        <div className="flex items-center gap-2">
          <FileOutput className="w-5 h-5 text-primary" />
          <h2 className="text-base font-bold uppercase tracking-wider text-foreground">
            AI Clinical Consensus Report
          </h2>
        </div>
        {output && (
          <motion.button
            initial={{ opacity: 0, scale: 0.8 }}
            animate={{ opacity: 1, scale: 1 }}
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.95 }}
            onClick={handleCopy}
            className="flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-medium text-muted-foreground hover:text-foreground bg-input hover:bg-muted/80 border border-border transition-all duration-200 cursor-pointer shadow-sm"
            aria-label="Copy to clipboard"
          >
            {copied ? (
              <>
                <Check className="w-4 h-4 text-emerald-400" />
                <span className="text-emerald-400">Copied</span>
              </>
            ) : (
              <>
                <Copy className="w-4 h-4" />
                Copy Report
              </>
            )}
          </motion.button>
        )}
      </div>

      <div className="flex-1">
        <AnimatePresence mode="wait">
          {isLoading ? (
            <motion.div
              key="loading"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
            >
              <SkeletonLoader />
            </motion.div>
          ) : output ? (
            <motion.div
              key="output"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="flex flex-col gap-8"
            >
              {output.map((section, idx) => {
                const IconComp = iconMap[section.icon as keyof typeof iconMap] || Dna;
                return (
                  <motion.div
                    key={idx}
                    initial={{ opacity: 0, y: 15 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: idx * 0.15 }}
                    className="flex flex-col gap-3"
                  >
                    <div className="flex items-center gap-3 mb-1">
                      <div className={`p-2.5 rounded-xl ${bgColorMap[section.icon as keyof typeof bgColorMap]}`}>
                        <IconComp className={`w-5 h-5 ${iconColorMap[section.icon as keyof typeof iconColorMap]}`} />
                      </div>
                      <h3 className="text-lg font-bold text-foreground tracking-wide">
                        {section.title}
                      </h3>
                    </div>
                    <div className="pl-14 text-sm">
                      {renderFormattedText(section.content)}
                    </div>
                  </motion.div>
                )
              })}

              {/* 🎯 Beautiful section for clinical data and image gallery at the end of the report */}
              {(clinicalData || (images?.mri && images.mri.length > 0) || (images?.pathology && images.pathology.length > 0)) && (
                <div className="mt-8 pt-8 border-t border-border/40 grid grid-cols-1 lg:grid-cols-2 gap-8">

                  {/* Clinical data with small badge styles */}
                  {clinicalData && (
                    <div className="flex flex-col gap-4">
                      <div className="flex items-center gap-2 text-emerald-400">
                        <ClipboardList className="w-5 h-5" />
                        <h3 className="font-semibold tracking-wide">Extracted Clinical Profile</h3>
                      </div>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 bg-black/20 rounded-xl p-5 border border-emerald-500/10">
                        {clinicalData.split('\n').filter((line: string) => line.includes(':')).map((line: string, idx: number) => {
                          const [key, ...valueArr] = line.split(':');
                          const value = valueArr.join(':').trim();
                          return (
                            <div key={idx} className="flex flex-col bg-white/5 px-3 py-2 rounded-lg border border-white/5">
                              <span className="text-[10px] text-emerald-400/80 uppercase tracking-wider font-semibold">{key.trim()}</span>
                              <span className="text-sm text-foreground/90 font-medium mt-0.5">{value}</span>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {/* Image Gallery */}
                  <div className="flex flex-col gap-6">
                    {images?.mri && images.mri.length > 0 && (
                      <div className="flex flex-col gap-3">
                        <div className="flex items-center gap-2 text-cyan-400">
                          <ImageIcon className="w-5 h-5" />
                          <h3 className="font-semibold tracking-wide">MRI Samples</h3>
                        </div>
                        <div className="flex gap-3 overflow-x-auto pb-2 scrollbar-thin">
                          {images.mri.map((b64: string, i: number) => (
                            <img key={`mri-${i}`} src={`data:image/jpeg;base64,${b64}`} alt={`MRI ${i + 1}`} className="h-28 w-32 object-cover rounded-lg border border-cyan-500/20 shrink-0" />
                          ))}
                        </div>
                      </div>
                    )}

                    {images?.pathology && images.pathology.length > 0 && (
                      <div className="flex flex-col gap-3">
                        <div className="flex items-center gap-2 text-rose-400">
                          <ImageIcon className="w-5 h-5" />
                          <h3 className="font-semibold tracking-wide">Pathology Patches</h3>
                        </div>
                        <div className="flex gap-3 overflow-x-auto pb-2 scrollbar-thin">
                          {images.pathology.map((b64: string, i: number) => (
                            <img key={`path-${i}`} src={`data:image/jpeg;base64,${b64}`} alt={`Pathology ${i + 1}`} className="h-28 w-32 object-cover rounded-lg border border-rose-500/20 shrink-0" />
                          ))}
                        </div>
                      </div>
                    )}
                  </div>

                </div>
              )}
            </motion.div>
          ) : (
            <motion.div
              key="empty"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
            >
              <EmptyState />
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </motion.div>
  )
}

// ─── Main Dashboard Page ────────────────────────────────────────

export default function Home() {
  const [patientFiles, setPatientFiles] = useState<File[]>([])
  const [localPath, setLocalPath] = useState("")
  const [otherInfo, setOtherInfo] = useState("")
  const [isLoading, setIsLoading] = useState(false)
  const [output, setOutput] = useState<OutputSection[] | null>(null)

  // New states for gallery, text, and server status
  const [images, setImages] = useState<ImageGallery>({ mri: [], pathology: [] })
  const [clinicalData, setClinicalData] = useState<string | null>(null)
  const [aiStatus, setAiStatus] = useState<'offline' | 'loading' | 'online' | 'processing'>('offline')

  const apiUrl = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

  // 🎯 Polling Effect to check if the server is alive
  useEffect(() => {
    let interval: NodeJS.Timeout;
    const checkStatus = async () => {
      try {
        const res = await fetch(`${apiUrl}/status`);
        if (res.ok) {
          setAiStatus(prev => prev === 'processing' ? 'processing' : 'online');
        } else {
          setAiStatus('offline');
        }
      } catch (e) {
        setAiStatus('offline');
      }
    };

    setAiStatus('loading');
    checkStatus();
    interval = setInterval(checkStatus, 3000);
    return () => clearInterval(interval);
  }, [apiUrl]);

  const handleGenerate = useCallback(async () => {
    if (!localPath.trim()) {
      alert("Please provide the absolute folder path!");
      return;
    }

    setIsLoading(true)
    setAiStatus('processing')
    setOutput(null)
    setImages({ mri: [], pathology: [] })
    setClinicalData(null)

    try {
      const formData = new FormData()
      formData.append("local_path", localPath.trim())
      formData.append("other_info", otherInfo || "")

      const response = await fetch(`${apiUrl}/analyze`, {
        method: "POST",
        body: formData,
      })

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`Server Error (${response.status})`)
      }

      const data = await response.json()

      if (data.error) {
        throw new Error(`AI Processing Error: ${data.error}`)
      }

      setOutput(data.output)
      setImages(data.images || { mri: [], pathology: [] })
      setClinicalData(data.clinical_data)

    } catch (error) {
      console.error("Inference Error:", error)
      alert(error instanceof Error ? error.message : "Connection failed! Check if Python backend is running.")
    } finally {
      setIsLoading(false)
      setAiStatus('online')
    }
  }, [localPath, otherInfo, apiUrl])

  return (
    <div className="relative min-h-screen bg-background bg-radial-glow overflow-x-hidden">
      <div
        className="fixed inset-0 opacity-[0.015] pointer-events-none"
        style={{
          backgroundImage:
            "linear-gradient(rgba(255,255,255,0.1) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.1) 1px, transparent 1px)",
          backgroundSize: "60px 60px",
        }}
      />

      <div className="relative z-10 flex flex-col gap-6 max-w-[1200px] mx-auto p-4 lg:p-6 pb-20">

        {/* Header with Smart Status */}
        <Header aiStatus={aiStatus} />

        {/* 🎯 Single Column Layout: Form Top, Output Bottom */}
        <div className="flex flex-col gap-8 flex-1">

          <div className="glass rounded-2xl p-6 shadow-sm border border-border/50">
            <InputPanel
              patientFiles={patientFiles}
              localPath={localPath}
              otherInfo={otherInfo}
              isLoading={isLoading}
              aiStatus={aiStatus}
              onPatientFilesChange={setPatientFiles}
              onLocalPathChange={setLocalPath}
              onOtherInfoChange={setOtherInfo}
              onGenerate={handleGenerate}
            />
          </div>

          <div className="glass rounded-2xl p-6 lg:p-10 shadow-lg border border-primary/20 min-h-[500px]">
            <OutputPanel isLoading={isLoading} output={output} images={images} clinicalData={clinicalData} />
          </div>

        </div>

        <div className="text-center py-4">
          <p className="text-xs text-muted-foreground/40 font-medium">
            OncoGemma v2.0 - Professor Edition &mdash; For clinical decision support only. Not a
            substitute for professional medical judgment.
          </p>
        </div>
      </div>
    </div>
  )
}