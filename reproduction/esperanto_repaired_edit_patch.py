from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text()
def change(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
change("        # NOTE(j_luo) Use dictionary to save every state.",
"""        full_eval = not self.training and __import__('os').environ.get('EPO_FULL_EVAL') == '1'
        # NOTE(j_luo) Use dictionary to save every state.""")
change("            fs[(0, 0)] = get_zeros(nk, nl)",
"""            fs[(0, 0)] = get_zeros(nk, nl)
            if full_eval:
                for j in range(1,mll+1):
                    fs[(0,j)] = get_zeros(nk,nl).fill_(j*max(3.5,float(self.ins_del_cost)))""")
change("""                min_ll = max(kl - 2, 1)
                max_ll = min(kl + 3, mll + 1)""",
"""                min_ll = 1 if full_eval else max(kl - 2, 1)
                max_ll = mll + 1 if full_eval else min(kl + 3, mll + 1)""")
change("        if g.one2two and (kl - 1, ll - 2) in fs:",
"""        if (g.one2two and not self.training and __import__('os').environ.get('EPO_FULL_EVAL') == '1'
                and ll > 2*kl and (kl,ll-1) in fs):
            # The one-to-two grammar needs an independent insertion beyond its length ceiling.
            # Same penalty for all candidates; no annotation or identity is consulted.
            transitions.append(fs[(kl,ll-1)] + max(3.5,float(self.ins_del_cost)))
        if g.one2two and (kl - 1, ll - 2) in fs:""")
p.write_text(s)
