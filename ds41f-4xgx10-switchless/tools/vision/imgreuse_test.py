#!/usr/bin/env python3
"""Image prefix reuse on a live server (issue 4): follow-up turns of a conversation with images must reuse their
prefix and answer as the same request does cold; another image of the same size must not pass for the first.
  imgreuse_test.py URL RESTART_FRONT_CMD     (the command restarts the front-end, which empties its session table)"""
import base64, io, json, subprocess, sys, time, urllib.request
from PIL import Image, ImageDraw
URL, RESTART = sys.argv[1], sys.argv[2]
fails = 0
def check(ok, what):
    global fails
    fails += not ok
    print('  %s: %s' % ('ok' if ok else 'FAIL', what), flush=True)
def img(colour, size=(448, 448), mark=None):
    im = Image.new('RGB', size, colour)
    if mark:
        d = ImageDraw.Draw(im)
        d.rectangle([size[0] // 4, size[1] // 4, 3 * size[0] // 4, 3 * size[1] // 4], fill=mark)
    b = io.BytesIO(); im.save(b, 'PNG')
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()}}
def chat(messages, max_tokens=24):
    body = {'model': 'test', 'messages': messages, 'max_tokens': max_tokens, 'temperature': 0.0, 'stream': True,
            'stream_options': {'include_usage': True}, 'chat_template_kwargs': {'thinking': False}}
    r = urllib.request.Request(URL, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    t0 = time.time(); first = None; text = ''; usage = {}
    with urllib.request.urlopen(r, timeout=900) as resp:
        for line in resp:
            line = line.strip()
            if not line.startswith(b'data:') or line.endswith(b'[DONE]'): continue
            d = json.loads(line[5:])
            if d.get('usage'): usage = d['usage']
            for c in d.get('choices', []):
                t = c.get('delta', {}).get('content') or ''
                if t and first is None: first = time.time() - t0
                text += t
    return dict(text=text, ttft=first, prompt=usage.get('prompt_tokens', 0), cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0))
def show(name, r):
    print('  %-22s prompt %6d, cached %6d, first token %.2f s: %r' % (name, r['prompt'], r['cached'], r['ttft'] or -1, r['text'][:60]), flush=True)
    return r
def restart():
    subprocess.run(RESTART, shell=True, check=True)
U = lambda *parts: {'role': 'user', 'content': list(parts)}
T = lambda s: {'type': 'text', 'text': s}
A = lambda s: {'role': 'assistant', 'content': s}
Q = 'What colour is this image? Answer with one word.'
filler = ' '.join('Note %d: the meeting moved to room %d on floor %d.' % (i, 100 + i % 37, i % 9) for i in range(1500))

print('1. a conversation with one image: every later turn reuses the image')
red, blue = img('red'), img('blue')
t1 = show('turn 1 (cold)', chat([U(red, T(Q))]))
m2 = [U(red, T(Q)), A(t1['text']), U(T('And in German? One word.'))]
t2 = show('turn 2', chat(m2))
m3 = m2 + [A(t2['text']), U(T('Name one fruit of that colour. One word.'))]
t3 = show('turn 3', chat(m3))
check('red' in t1['text'].lower(), 'turn 1 names the colour')
check(t2['cached'] >= t1['prompt'] - 16, 'turn 2 reused turn 1 with its image (%d of %d cached)' % (t2['cached'], t2['prompt']))
check(t3['cached'] >= t2['prompt'] - 16, 'turn 3 reused turn 2 (%d of %d cached)' % (t3['cached'], t3['prompt']))
t1b = show('turn 1 again', chat([U(red, T(Q))]))
check(t1b['cached'] > 0 and t1b['text'] == t1['text'], 'the same image turn again: a fork of the session, same answer (%d cached)' % t1b['cached'])

print('2. another image of the same size in the same place is not the first')
b1 = show('blue, same size', chat([U(blue, T(Q))]))
check('blue' in b1['text'].lower(), 'the answer is about the new image')
check(b1['cached'] < 64, 'nothing of the red image was reused (%d cached)' % b1['cached'])
mb = [U(blue, T(Q)), A(t1['text']), U(T('And in German? One word.'))]  # the red conversation's text around the blue image: may reuse the blue turn, never the red
b2 = show('blue in red\'s text', chat(mb))
check(b2['cached'] <= b1['prompt'], 'at most the blue turn was reused under the blue image (%d cached)' % b2['cached'])
m4 = m3 + [A(t3['text']), U(T('And a vegetable? One word.'))]
t4 = show('red, turn 4', chat(m4))
check(t4['cached'] >= t3['prompt'] - 16, 'the red conversation still continues from its own session (%d of %d cached)' % (t4['cached'], t4['prompt']))

print('3. two images, the second changes: nothing of the old second image is reused')
g, y, w = img('green'), img('yellow'), img('white', mark='black')
Q2 = 'Name the colours of the two images, in order, two words.'
c1 = show('green, yellow', chat([U(g, y, T(Q2))]))
c2 = show('green, white/black', chat([U(g, w, T(Q2))]))
check(c2['cached'] < 100, 'nothing at or past the changed image was reused (%d cached)' % c2['cached'])
check('yellow' not in c2['text'].lower(), 'the second answer is not about the old second image')

print('4. a long text turn after an image (read in chunks, between other work)')
ml = [U(red, T(Q)), A(t1['text']), U(T(filler + '\nWhich room is in note 700? Then say the image\'s colour again.'))]
l1 = show('long follow-up', chat(ml, 40))
check(l1['cached'] >= t1['prompt'] - 16, 'the image was reused under the long turn (%d cached)' % l1['cached'])

print('5. the same requests cold (front-end restarted: an empty table) answer the same')
warm = {'turn 2': (m2, t2), 'turn 3': (m3, t3), 'turn 4': (m4, t4), 'two images b': ([U(g, w, T(Q2))], c2), 'long follow-up': (ml, l1)}
for name, (msgs, was) in warm.items():
    restart()
    r = show(name + ' cold', chat(msgs, 40 if name == 'long follow-up' else 24))
    check(r['cached'] == 0, '%s was read cold' % name)
    check(r['text'] == was['text'], '%s: the reused run answered as the cold one' % name)
    print('    first token: %.2f s reused, %.2f s cold' % (was['ttft'], r['ttft']))
print('imgreuse_test: %s' % ('FAILED (%d)' % fails if fails else 'passed'))
sys.exit(1 if fails else 0)
