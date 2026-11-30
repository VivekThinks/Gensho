import { useState } from 'react'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'

type Detection = {
  text: string
  confidence: number
  box: [number, number, number, number] // x1, y1, x2, y2 in image pixels
  flatness?: number
}

type Bubble = Detection & {
  id: number
  line_count: number
  translation: string | null
}

type OcrResponse = {
  filename: string
  width: number
  height: number
  count: number
  bubbles: Bubble[]
  skipped: Detection[]
  translation_error: string | null
  rendered_image: string | null
}

function App() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [ocr, setOcr] = useState<OcrResponse | null>(null)

  async function analyzePage() {
    if (!selectedFile) return

    const formData = new FormData()
    formData.append('file', selectedFile)

    setLoading(true)
    setError(null)
    setOcr(null)

    try {
      const response = await fetch(`${API_URL}/ocr`, {
        method: 'POST',
        body: formData,
      })
      const result = await response.json()

      if (!response.ok) {
        throw new Error(result.detail || 'OCR failed')
      }

      setOcr(result as OcrResponse)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Something went wrong')
    } finally {
      setLoading(false)
    }
  }

  function handleFileChange(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]

    if (!file) return

    setSelectedFile(file)
    setPreview(URL.createObjectURL(file))
    setOcr(null)
    setError(null)
  }

  return (
    <main className="app">
      <nav className="navbar">
        <div className="brand">
  <span className="brand-p">G</span>
  <span>ensho</span>
</div>
        <span className="nav-label">AI Manhwa Translation Agent</span>
      </nav>

      <section className="hero">
        <span className="eyebrow">YOUR PERSONAL MANHWA TRANSLATOR</span>
        <h1>
          Read beyond
          <br />
          <span>the language barrier.</span>
        </h1>
        <p>
          Upload a manhwa page. Gensho will analyze the artwork,
          understand the dialogue, and translate it while preserving the
          original reading experience.
        </p>
      </section>

      <section className="workspace">
        <div className="workspace-heading">
          <div>
            <h2>Translation workspace</h2>
            <p>Start by uploading a page from your device.</p>
          </div>
          <span className="status">AGENT IDLE</span>
        </div>

        <label className="upload-area">
          {preview ? (
            <div className="preview-container">
              <img src={preview} alt="Selected manhwa page" />
              <span className="preview-label">PAGE SELECTED</span>
            </div>
          ) : (
            <>
              <div className="upload-icon">↑</div>
              <h3>Drop your page here</h3>
              <p>or click to browse your files</p>
              <span className="file-types">PNG · JPG · JPEG · WEBP</span>
            </>
          )}

          <input
            type="file"
            accept="image/png,image/jpeg,image/webp"
            onChange={handleFileChange}
            hidden
          />
        </label>

        {selectedFile && (
          <div className="selected-file">
            <div>
              <strong>{selectedFile.name}</strong>
              <span>
                {(selectedFile.size / 1024 / 1024).toFixed(2)} MB
              </span>
            </div>
            <button
              className="remove-button"
              onClick={() => {
                setSelectedFile(null)
                setPreview(null)
                setOcr(null)
                setError(null)
              }}
            >
              Remove
            </button>
          </div>
        )}

        <button
          className="translate-button"
          disabled={!selectedFile || loading}
          onClick={analyzePage}
        >
          {loading ? 'Reading and translating...' : 'Analyze page'}
          <span>→</span>
        </button>

        {error && <p style={{ color: '#f87171', fontSize: 13 }}>{error}</p>}

        {ocr && preview && (
          <div style={{ marginTop: 24 }}>
            {ocr.rendered_image && (
              <div style={{ marginBottom: 28 }}>
                <h3 style={{ fontSize: 15, margin: '0 0 10px' }}>
                  Translated page
                </h3>
                <img
                  src={ocr.rendered_image}
                  alt="Translated page"
                  style={{ width: '100%', display: 'block' }}
                />
              </div>
            )}

            <h3 style={{ fontSize: 15, margin: '0 0 10px' }}>
              Detected bubbles ({ocr.count})
            </h3>

            {/* Boxes are positioned in % so they stay aligned at any display size */}
            <div style={{ position: 'relative', width: '100%' }}>
              <img
                src={preview}
                alt="OCR result"
                style={{ width: '100%', display: 'block' }}
              />

              {/* Skipped text (sound effects / art): dashed grey */}
              {ocr.skipped.map((d, i) => {
                const [x1, y1, x2, y2] = d.box
                return (
                  <div
                    key={`s${i}`}
                    title={`Skipped: ${d.text} (flatness ${d.flatness})`}
                    style={{
                      position: 'absolute',
                      left: `${(x1 / ocr.width) * 100}%`,
                      top: `${(y1 / ocr.height) * 100}%`,
                      width: `${((x2 - x1) / ocr.width) * 100}%`,
                      height: `${((y2 - y1) / ocr.height) * 100}%`,
                      border: '2px dashed #9ca3af',
                      boxSizing: 'border-box',
                    }}
                  />
                )
              })}

              {/* Bubbles: solid purple with a number */}
              {ocr.bubbles.map((b) => {
                const [x1, y1, x2, y2] = b.box
                return (
                  <div
                    key={b.id}
                    title={`${b.text}${b.translation ? ' → ' + b.translation : ''}`}
                    style={{
                      position: 'absolute',
                      left: `${(x1 / ocr.width) * 100}%`,
                      top: `${(y1 / ocr.height) * 100}%`,
                      width: `${((x2 - x1) / ocr.width) * 100}%`,
                      height: `${((y2 - y1) / ocr.height) * 100}%`,
                      border: '2px solid #a78bfa',
                      background: 'rgba(167, 139, 250, 0.15)',
                      boxSizing: 'border-box',
                    }}
                  >
                    <span
                      style={{
                        position: 'absolute',
                        top: -10,
                        left: -10,
                        background: '#a78bfa',
                        color: '#15121d',
                        borderRadius: 9,
                        padding: '0 6px',
                        fontSize: 11,
                        fontWeight: 700,
                      }}
                    >
                      {b.id}
                    </span>
                  </div>
                )
              })}
            </div>

            <ol style={{ marginTop: 16, paddingLeft: 20, fontSize: 14 }}>
              {ocr.bubbles.map((b) => (
                <li key={b.id} style={{ marginBottom: 10 }}>
                  <div>
                    {b.text}{' '}
                    <span style={{ color: '#99938c' }}>
                      ({(b.confidence * 100).toFixed(0)}%, {b.line_count}{' '}
                      {b.line_count === 1 ? 'line' : 'lines'})
                    </span>
                  </div>
                  {b.translation && (
                    <div style={{ color: '#c4b5fd', fontWeight: 600 }}>
                      → {b.translation}
                    </div>
                  )}
                </li>
              ))}
            </ol>

            {ocr.translation_error && (
              <p style={{ color: '#fbbf24', fontSize: 13 }}>
                Translation problem: {ocr.translation_error}
              </p>
            )}

            {ocr.skipped.length > 0 && (
              <p style={{ color: '#99938c', fontSize: 12 }}>
                Skipped {ocr.skipped.length} text region(s) on busy backgrounds
                (dashed grey), likely sound effects or art.
              </p>
            )}
          </div>
        )}

        <p className="workspace-note">
          Next up: erase the original text and write the English in.
        </p>
      </section>

      <footer>
        <span>Gensho © 2026</span>
        <span>Built for readers, powered by AI.</span>
      </footer>
    </main>
  )
}

export default App