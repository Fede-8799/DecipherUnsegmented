const { spawn } = require('node:child_process');
const fs = require('node:fs/promises');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const { DefaultArtifactClient } = require('@actions/artifact');

const limit = 16 * 1024 * 1024;
const namePattern = /^[a-z0-9-]{1,120}$/;
const client = new DefaultArtifactClient();

async function service(req, res) {
  const name = req.url.slice(1);
  if (!namePattern.test(name)) {
    res.writeHead(400).end();
    return;
  }
  const temp = await fs.mkdtemp(path.join(os.tmpdir(), 'gothic-msg-'));
  const file = path.join(temp, 'message.bin');
  try {
    if (req.method === 'PUT') {
      const chunks = [];
      let size = 0;
      for await (const chunk of req) {
        size += chunk.length;
        if (size > limit) {
          res.writeHead(413).end();
          return;
        }
        chunks.push(chunk);
      }
      await fs.writeFile(file, Buffer.concat(chunks));
      await client.uploadArtifact(name, [file], temp, { retentionDays: 1, compressionLevel: 0 });
      res.writeHead(201).end();
    } else if (req.method === 'GET') {
      const { artifact } = await client.getArtifact(name);
      if (artifact.size > limit + 4096) {
        res.writeHead(413).end();
        return;
      }
      await client.downloadArtifact(artifact.id, { path: temp });
      const data = await fs.readFile(file);
      if (data.length > limit) {
        res.writeHead(413).end();
        return;
      }
      res.writeHead(200).end(data);
    } else if (req.method === 'DELETE') {
      await client.deleteArtifact(name);
      res.writeHead(204).end();
    } else {
      res.writeHead(405).end();
    }
  } catch (err) {
    if (req.method === 'GET' && (err.name === 'ArtifactNotFoundError' || err.constructor.name === 'ArtifactNotFoundError')) {
      res.writeHead(404).end();
    } else {
      // Never include a service response or signed URL in the job logs.
      process.stderr.write(`Artifact transport error ${req.method} ${name} ${err.constructor.name}\n`);
      res.writeHead(502).end();
    }
  } finally {
    await fs.rm(temp, { recursive: true, force: true });
  }
}

const server = http.createServer((req, res) => {
  service(req, res).catch(() => res.writeHead(500).end());
});
server.listen(0, '127.0.0.1', () => {
  const env = { ...process.env, GOTHIC_RELAY_URL: `http://127.0.0.1:${server.address().port}` };
  delete env.ACTIONS_RUNTIME_TOKEN;
  delete env.ACTIONS_RESULTS_URL;
  const script = path.join(process.env.GITHUB_WORKSPACE, 'reproduction/gothic_dist/run-rank.sh');
  const child = spawn('bash', [script], { env, stdio: 'inherit' });
  child.on('error', () => { process.exitCode = 1; server.close(); });
  child.on('exit', (code) => { process.exitCode = code ?? 1; server.close(); });
  process.on('SIGTERM', () => child.kill('SIGTERM'));
});
