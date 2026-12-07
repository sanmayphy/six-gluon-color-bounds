      PROGRAM DUMP_JAMPS
C     Reads points (MG5 convention: p1,p2 incoming, E>0) from points.txt and writes, for every
C     helicity combination, the colour-summed |M|^2 (no averaging) and the 120 colour-flow JAMPs.
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB, NCOLOR
      PARAMETER (NEXTERNAL=6, NCOMB=64, NCOLOR=120)
      REAL*8 P(0:3,NEXTERNAL), MATRIX, VAL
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
      OPEN(10, FILE='points.txt', STATUS='OLD')
      OPEN(11, FILE='mg5_dump.txt', STATUS='REPLACE')
      READ(10,*) NPTS
      WRITE(11,*) 'G', G
      DO IPT = 1, NPTS
        DO I = 1, NEXTERNAL
          READ(10,*) (P(J,I), J=0,3)
        ENDDO
        DO IHEL = 1, NCOMB
          VAL = MATRIX(P, NHEL(1,IHEL), JC)
          WRITE(11,'(A,I6,I4,6I3,ES25.16)') 'M ', IPT, IHEL,
     $      (NHEL(I,IHEL), I=1,NEXTERNAL), VAL
          DO I = 1, NCOLOR
            WRITE(11,'(A,I6,I4,I5,2ES25.16)') 'J ', IPT, IHEL, I,
     $        DBLE(JAMPOUT(I)), DIMAG(JAMPOUT(I))
          ENDDO
        ENDDO
      ENDDO
      OPEN(12, FILE='mg5_cf.txt', STATUS='REPLACE')
      DO I = 1, NCOLOR
        WRITE(12,'(120ES25.16)') (CFOUT(I,J), J=1,NCOLOR)
      ENDDO
      END
