// Puts the three networks the page runs in public/models, downloading any that
// are missing from the repository's fp16-weights release and checking each one
// against models.json. Runs before `npm run dev` and `npm run build`.
// A network exported locally (scripts/export_onnx.py) that differs is kept,
// with a warning.
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'

const RELEASE = 'https://github.com/LargoLardo/lard_plays_chess/releases/download/fp16-weights'
const dir = new URL('../public/models/', import.meta.url)
const manifest = JSON.parse(readFileSync(new URL('../models.json', import.meta.url), 'utf8'))
const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex')

mkdirSync(dir, { recursive: true })
for (const [name, { bytes, sha256: want }] of Object.entries(manifest)) {
  const file = new URL(`${name}.onnx`, dir)
  if (existsSync(file)) {
    if (sha256(readFileSync(file)) !== want) console.warn(`models: ${name}.onnx differs from models.json; using it anyway`)
    continue
  }
  process.stdout.write(`models: downloading ${name}.onnx (${(bytes / 1e6).toFixed(1)} MB)… `)
  const res = await fetch(`${RELEASE}/web-${name}.onnx`)
  if (!res.ok) throw new Error(`could not download ${name}.onnx: ${res.status} ${res.statusText}`)
  const data = Buffer.from(await res.arrayBuffer())
  if (data.length !== bytes || sha256(data) !== want) throw new Error(`${name}.onnx does not match models.json`)
  writeFileSync(file, data)
  console.log('done')
}
