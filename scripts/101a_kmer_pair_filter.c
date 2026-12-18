/* DsuzINV script 101a: keep read pairs that come from target regions.
 * Usage: 101a_kmer_pair_filter genome.fa targets.bed < interleaved.fastq > kept.fastq   (counts on stderr)
 * A pair is kept if at least one of its 25-mers (either strand) equals a 25-mer of the target regions that occurs once
 * in the genome. Both mates are written for whole-genome alignment.
 * Pairs without an exact match to a unique target 25-mer are discarded. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define K 25
#ifndef BITS
#define BITS 26
#endif
#define SZ (1u<<BITS)
#define MASK ((1ULL<<(2*K))-1)
static uint64_t *T; static uint8_t *C; static int8_t code[256];
static inline uint32_t h(uint64_t x){ return (uint32_t)((x*0x9E3779B97F4A7C15ULL)>>(64-BITS)); }
static inline int64_t find(uint64_t x){ uint32_t i=h(x); while(T[i]!=~0ULL){ if(T[i]==x) return i; i=(i+1)&(SZ-1);} return -1; }
static void put(uint64_t x) {
  static size_t used = 0;
  uint32_t i = h(x);
  while (T[i] != ~0ULL) {
    if (T[i] == x) return;
    i = (i + 1) & (SZ - 1);
  }
  /* find() requires an empty slot to terminate. */
  if (++used >= SZ) {
    fprintf(stderr, "Too many target k-mers. Increase BITS.\n");
    exit(11);
  }
  T[i] = x;
}
#define SCAN(s,n,BODY) { uint64_t f=0,r=0; int l=0; for(size_t q=0;q<(size_t)(n);q++){ int c=code[(unsigned char)(s)[q]]; \
  if(c<0){l=0;continue;} f=((f<<2)|c)&MASK; r=(r>>2)|((uint64_t)(3-c)<<(2*(K-1))); if(++l>=K){ uint64_t x=f<r?f:r; BODY } } }
int main(int a,char**v){
  if(a!=3) return 2;
  memset(code,-1,256); code['A']=code['a']=0; code['C']=code['c']=1; code['G']=code['g']=2; code['T']=code['t']=3;
  T=malloc(8ULL*SZ); C=calloc(SZ,1);
  if (!T || !C) return 12;
  memset(T,0xff,8ULL*SZ);
  size_t cap=400000000,n=0; char*g=malloc(cap); static char line[1<<20]; char names[5000][64]; size_t st[5001]; int nc=0;
  if (!g) return 12;
  FILE*f=fopen(v[1],"r"); if(!f) return 3;
  while(fgets(line,sizeof line,f)){ size_t L=strcspn(line,"\r\n"); if(line[0]=='>'){ if(nc>=5000) return 4; if(sscanf(line+1,"%63s",names[nc])!=1) return 4; st[nc++]=n; }
    else { if(n+L>cap) return 5; memcpy(g+n,line,L); n+=L; } }
  if(ferror(f) || !nc || !n) return 4;
  st[nc]=n; fclose(f);
  f=fopen(v[2],"r"); if(!f) return 6; size_t tb=0; char cn[64]; long s,e;
  while (fgets(line, sizeof line, f)) {
    char extra;
    if (sscanf(line, "%63s %ld %ld %c", cn, &s, &e, &extra) != 3) return 8;
    int i = 0;
    while (i < nc && strcmp(names[i], cn)) i++;
    if (i == nc) return 7;
    if (s < 0 || e <= s || (size_t)e > st[i+1] - st[i]) return 8;
    SCAN(g+st[i]+s, e-s, put(x);)
    tb += e-s;
  }
  if (ferror(f) || !tb) return 8;
  fclose(f);
  for(int i=0;i<nc;i++) SCAN(g+st[i],st[i+1]-st[i],{ int64_t j=find(x); if(j>=0&&C[j]<255) C[j]++; })
  size_t nt=0,nu=0; for(size_t i=0;i<SZ;i++) if(T[i]!=~0ULL){ nt++; nu+=C[i]==1; }
  fprintf(stderr,"genome %zu bp, %d sequences; target %zu bp; %zu distinct 25-mers, %zu occur once\n",n,nc,tb,nt,nu); free(g);
  static char L8[8][4096]; size_t np=0,nk=0; 
  for(;;){ int i; for(i=0;i<8;i++) if(!fgets(L8[i],4096,stdin)) break; if(i==0) break; if(i<8) return 9;
    if(L8[0][0]!='@'||L8[4][0]!='@'||L8[2][0]!='+'||L8[6][0]!='+') return 10;
    for (int m=1; m<8; m+=4) {
      if (strcspn(L8[m], "\r\n") != strcspn(L8[m+2], "\r\n")) return 10;
    }
    np++; int hit=0; for(int m=1;m<8&&!hit;m+=4){ size_t len=strcspn(L8[m],"\r\n"); SCAN(L8[m],len,{ int64_t j=find(x); if(j>=0&&C[j]==1){hit=1;break;} }) }
    if(hit){ nk++; for(i=0;i<8;i++) fputs(L8[i],stdout); } }
  if (ferror(stdin) || fflush(stdout) || ferror(stdout)) return 13;
  fprintf(stderr,"pairs read %zu, kept %zu\n",np,nk); return 0; }
