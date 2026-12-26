LOGO = """<svg width="40" height="40" viewBox="0 0 44 44"><rect width="44" height="44" rx="14" fill="#103f32"/><path d="M11 31Q5 10 34 9Q35 35 15 33L29 15Z" fill="#c6f779"/></svg>"""


def botanical():
    veins = ''
    for n in range(36):
        y = 360-n*9
        for sign in [-1,1]:
            veins += f'<path d="M224 {y} q{sign*80} -34 {sign*137} -123" opacity="{.5 if n%4==0 else .19}" stroke-width="{1.7 if n%4==0 else .8}"/>'
    return f"""<svg viewBox="0 0 460 440" class="botany" aria-label="Illustrated leaf in a moving scan frame" role="img">
    <defs><linearGradient id="blade" x2=".35" y2="1"><stop stop-color="#e5ff8b"/><stop offset=".44" stop-color="#95cf42"/><stop offset="1" stop-color="#177046"/></linearGradient>
    <path id="outline" d="M224 371 C72 307 89 164 224 27 C329 162 396 291 224 371"/>
    <clipPath id="mask"><use href="#outline"/></clipPath>
    <pattern id="dots" width="17" height="17" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r=".9" fill="#b8f89a" opacity=".28"/></pattern></defs>
    <rect width="460" height="440" fill="url(#dots)"/>
    <g fill="none" stroke="#a7dd92" opacity=".24"><circle cx="230" cy="220" r="190"/><circle cx="230" cy="220" r="143" stroke-dasharray="4 6"/></g>
    <g transform="rotate(31 230 220)"><use href="#outline" fill="url(#blade)"/>
    <g clip-path="url(#mask)"><rect x="224" width="200" height="390" fill="#133e30" opacity=".39"/>
    <g stroke="#f1ffac" fill="none">{veins}</g></g>
    <path d="M224 48 L228 369 Q226 406 211 431 L205 430 Q220 399 220 368Z" fill="#d6ea77"/></g>
    <path d="M68 115V73H110 M350 73H392V115 M68 325V367H110 M350 367H392V325" fill="none" stroke="#defeb5" stroke-width="2"/>
    <path class="beam" d="M56 220H404" stroke="#dbff96" stroke-width="2"/>
    <g fill="#ddff9b" stroke="#fff"><circle cx="197" cy="206" r="4"/><circle cx="197" cy="206" r="13" fill="none"/>
    <path d="M210 206L263 153H422" fill="none"/><circle cx="422" cy="153" r="3"/></g></svg>"""

import base64


def illustration(svg, cls):
    styles = '<style>.beam{animation:sweep 4s ease-in-out infinite alternate;filter:drop-shadow(0 0 7px lime)}@keyframes sweep{from{transform:translateY(-130px)}to{transform:translateY(130px)}}@media(prefers-reduced-motion:reduce){.beam{animation:none}}</style>'
    svg = svg.replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" ').replace('</svg>',styles+'</svg>')
    data = base64.b64encode(svg.encode()).decode()
    return f'<img class="{cls}" alt="" src="data:image/svg+xml;base64,{data}">'
