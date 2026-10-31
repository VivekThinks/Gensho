
import { useState } from 'react'
import './App.css'

function App() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)

  function handleFileChange(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]

    if (!file) return

    setSelectedFile(file)
    setPreview(URL.createObjectURL(file))
  }

  return (
    <main className="app">
      <nav className="navbar">
        <div className="brand">
  <span className="brand-p">P</span>
  <span>anelix</span>
</div>
        <span className="nav-label">AI Manga Translation Agent</span>
      </nav>

      <section className="hero">
        <span className="eyebrow">YOUR PERSONAL MANGA TRANSLATOR</span>
        <h1>
          Read beyond
          <br />
          <span>the language barrier.</span>
        </h1>
        <p>
          Upload a manga or manhwa page. Panelix will analyze the artwork,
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
              <img src={preview} alt="Selected manga page" />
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
              }}
            >
              Remove
            </button>
          </div>
        )}

        <button className="translate-button" disabled={!selectedFile}>
          Analyze page
          <span>→</span>
        </button>

        <p className="workspace-note">
          Translation processing will be connected to the Panelix agent next.
        </p>
      </section>

      <footer>
        <span>Panelix © 2026</span>
        <span>Built for readers, powered by AI.</span>
      </footer>
    </main>
  )
}

export default App
