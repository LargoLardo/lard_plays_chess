// The three networks from the experiment. Elo is against Small at 0.2 s per move,
// over 400 games (runs/full in the repository).
export const ENGINES = [
  {
    id: 'small',
    name: 'Small',
    code: 'small',
    download: '29 MB',
    blocks: 8,
    loops: 1,
    weights: '14.5M',
    shape: '8 blocks',
    blurb: "neurochess's own network. Eight blocks, each with its own weights.",
    elo: 'Strongest',
  },
  {
    id: 'rec2',
    name: 'Looped',
    code: 'rec2',
    download: '11 MB',
    blocks: 2,
    loops: 4,
    weights: '5.1M',
    shape: '2 blocks × 4 loops',
    blurb: 'Runs the same two blocks four times: as much work as Small, a third of the weights.',
    elo: '−53 Elo',
    lichess: 'RecurrentLardo',
  },
  {
    id: 'plain2',
    name: 'Plain',
    code: 'plain2',
    download: '10 MB',
    blocks: 2,
    loops: 1,
    weights: '5.0M',
    shape: '2 blocks',
    blurb: "The looped network's two blocks, run once. Weaker, but faster, so it searches more.",
    elo: '−54 Elo',
  },
]

export const engineById = (id) => ENGINES.find((engine) => engine.id === id) || ENGINES[0]

export const THINKING_TIMES = [0.1, 0.5, 1, 2, 4]

// Where a network runs: onnxruntime-web's WebGPU backend, or WebAssembly on the CPU.
export const deviceName = (backend) => (backend === 'webgpu' ? 'GPU' : 'CPU')
