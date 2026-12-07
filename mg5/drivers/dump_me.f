      PROGRAM DUMP_ME
C     Reads points (MG5 convention: p1,p2 incoming, E>0) from points_me.txt and writes to mg5_me.txt:
C       64 header lines  'H', IHEL, NHEL(1..6)
C       one line per point: |M|^2 for the 64 helicities (colour-summed, no averaging), followed by
C       the colour-diagonal sums  sum_k CF(k,k) |JAMP_k|^2  for the same helicities.
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB, NCOLOR
      PARAMETER (NEXTERNAL=6, NCOMB=64, NCOLOR=120)
      REAL*8 P(0:3,NEXTERNAL), MATRIX, VAL(NCOMB), DIAG(NCOMB)
      INTEGER NHEL(NEXTERNAL,NCOMB), JC(NEXTERNAL), IHEL, I, J, NPTS, IPT
      COMMON/PROCESS_NHEL/NHEL
      COMPLEX*16 JAMPOUT(NCOLOR)
      REAL*8 CFOUT(NCOLOR,NCOLOR)
      COMMON/JAMPEXPORT/JAMPOUT,CFOUT
      INCLUDE 'coupl.inc'
      CALL SETPARA('../../Cards/param_card.dat')
      DO I = 1, NEXTERNAL
        JC(I) = 1
      ENDDO
      OPEN(10, FILE='points_me.txt', STATUS='OLD')
      OPEN(11, FILE='mg5_me.txt', STATUS='REPLACE')
      READ(10,*) NPTS
      WRITE(11,'(A,ES25.16)') 'G ', G
      DO IHEL = 1, NCOMB
        WRITE(11,'(A,I4,6I3)') 'H ', IHEL, (NHEL(I,IHEL), I=1,NEXTERNAL)
      ENDDO
      DO IPT = 1, NPTS
        DO I = 1, NEXTERNAL
          READ(10,*) (P(J,I), J=0,3)
        ENDDO
        DO IHEL = 1, NCOMB
          VAL(IHEL) = MATRIX(P, NHEL(1,IHEL), JC)
          DIAG(IHEL) = 0D0
          DO I = 1, NCOLOR
            DIAG(IHEL) = DIAG(IHEL) + CFOUT(I,I)*ABS(JAMPOUT(I))**2
          ENDDO
        ENDDO
        WRITE(11,'(128ES24.15)') (VAL(I), I=1,NCOMB), (DIAG(I), I=1,NCOMB)
      ENDDO
      END
